"""What the desktop app remembers: the index, transcripts, terminal sessions."""

import json
import threading

import pytest

pytest.importorskip("deepagents")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from loom.core import config as cfg
from loom.core import sessions
from loom.desktop import store


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    home = tmp_path / "loomhome"
    home.mkdir()
    monkeypatch.setenv("LOOM_HOME", str(home))
    monkeypatch.setattr(cfg, "USER_CONFIG_DIR", home)
    return home


@pytest.fixture
def project(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


def text(delta, agent="", kind="text"):
    return {"type": kind, "agent": agent, "delta": delta}


# ------------------------------------------------------------ transcripts


def test_deltas_become_one_block_per_speaker(tmp_path):
    t = store.Transcript(tmp_path / "t.jsonl")
    for event in (text("let me", kind="thinking"), text(" see", kind="thinking"), text("Hel"), text("sub ", "t1"),
                  text("lo"), text("work", "t1"), {"type": "tool", "agent": "", "id": "1"}, text("after"),
                  {"type": "turn_end"}):
        t.add(event)
    expected = [("thinking", "let me see"), ("text", "Hello"), ("text", "sub work"), ("tool", None),
                ("text", "after"), ("turn_end", None)]
    assert [(e["type"], e.get("delta")) for e in t.events] == expected
    # A reload has the same blocks; interleaved speakers may be written in the
    # order they finished.
    again = store.Transcript(tmp_path / "t.jsonl").events
    assert sorted(map(str, again)) == sorted(map(str, t.events))
    assert again[-1] == {"type": "turn_end"}


def test_an_answer_in_progress_is_in_memory_and_reaches_the_disk_when_closed(tmp_path):
    t = store.Transcript(tmp_path / "deep" / "t.jsonl")
    event = text("so ")
    t.add(event)
    t.add(text("far"))
    assert t.events[0]["delta"] == "so far"
    assert event["delta"] == "so "  # the caller is still sending its own event out
    assert store.Transcript(t.path).events == []
    t.close()
    t.close()
    assert store.Transcript(t.path).events == [text("so far")]


def test_a_transcript_keeps_every_script_and_line_break(tmp_path):
    said = "Grüße 你好 🎉\n\ttabs \"quotes\" \\ \r\n\x0b\x0c end"
    t = store.Transcript(tmp_path / "t.jsonl")
    t.add({"type": "user", "text": said})
    assert store.Transcript(t.path).events[0]["text"] == said


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\x85"])
def test_a_unicode_line_separator_does_not_lose_the_message(tmp_path, sep):
    t = store.Transcript(tmp_path / "t.jsonl")
    t.add({"type": "user", "text": f"pasted{sep}from a PDF"})
    assert store.Transcript(t.path).events == t.events


def test_a_transcript_cut_inside_a_character_still_opens(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_bytes('{"type": "user", "text": "hi"}\n{"type": "user", "text": "ü'.encode()[:-1])
    assert store.Transcript(path).events == [{"type": "user", "text": "hi"}]


def test_what_is_said_after_a_crash_is_kept(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"type": "user", "text": "hi"}\n{"type": "te')
    store.Transcript(path).add({"type": "user", "text": "are you back?"})
    assert [e["text"] for e in store.Transcript(path).events] == ["hi", "are you back?"]


# ------------------------------------------------------------ the index


def test_chats_and_preferences_survive_a_relaunch(project):
    s = store.Store()
    chat = s.create("code", str(project), {"mode": "plan"}, title="Größe  \t ändern 🎉")
    s.set_prefs(theme="dark")
    s.set_prefs(panel=True)
    again = store.Store()
    assert again.rows() == [chat]
    assert again.prefs == {"theme": "dark", "panel": True}


@pytest.mark.parametrize("junk", [b"", b"[{\"id\": \"a\"", b"{}", b"null", b"\xff\xfe", b"[1, null, {\"title\": \"no id\"}]"])
def test_a_damaged_index_opens_empty_and_can_be_used_again(home, junk):
    (home / "desktop").mkdir()
    (home / "desktop" / "chats.json").write_bytes(junk)
    (home / "desktop" / "prefs.json").write_bytes(junk if junk != b"{}" else b"[]")
    s = store.Store()
    assert s.rows() == [] and s.prefs == {}
    chat = s.create("chat", "", {})
    s.set_prefs(theme="light")
    assert [r["id"] for r in store.Store().rows()] == [chat["id"]]
    assert store.Store().prefs == {"theme": "light"}


def test_a_crash_while_saving_keeps_the_old_index(home, monkeypatch):
    s = store.Store()
    kept = s.create("chat", "", {})

    def power_cut(*a):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(store.os, "replace", power_cut)
        with pytest.raises(OSError):
            s.create("chat", "", {})
    assert [r["id"] for r in store.Store().rows()] == [kept["id"]]


def test_the_latest_chat_comes_first(monkeypatch):
    clock = iter(f"2026-01-01T00:00:{n:02d}" for n in range(60))
    monkeypatch.setattr(store, "_now", lambda: next(clock))
    s = store.Store()
    a, b = s.create("chat", "", {})["id"], s.create("chat", "", {})["id"]
    assert [r["id"] for r in s.rows()] == [b, a]
    s.touch(a)
    assert [r["id"] for r in s.rows()] == [a, b]


def test_rows_are_copies():
    s = store.Store()
    chat = s.create("chat", "", {}, title="mine")
    s.rows()[0]["title"] = "scribble"
    s.update(chat["id"], started=True)["title"] = "scribble"
    assert s.rows()[0]["title"] == "mine"
    with pytest.raises(KeyError):
        s.update("gone", title="x")


def test_many_threads_can_write_at_once(home):
    s = store.Store()
    failed = []

    def work(n):
        try:
            for i in range(8):
                chat = s.create("chat", "", {}, title=f"{n}-{i}")
                s.update(chat["id"], started=True)
                s.set_prefs(**{f"p{n}": i})
                if i % 2:
                    s.delete(chat["id"])
        except Exception as exc:  # noqa: BLE001
            failed.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failed == []
    again = store.Store()
    assert {r["title"] for r in again.rows()} == {f"{n}-{i}" for n in range(6) for i in range(0, 8, 2)}
    assert all(r["started"] for r in again.rows())
    assert again.prefs == {f"p{n}": 7 for n in range(6)}
    assert list((home / "desktop").glob("*.tmp")) == []


# ------------------------------------------------------------ deleting


def test_deleting_a_chat_takes_its_files_and_leaves_the_others(home):
    s = store.Store()
    gone, kept = s.create("chat", "", {}), s.create("chat", "", {})
    for chat in (gone, kept):
        save_thread(s.workspace(), chat["thread_id"], [HumanMessage("a secret")])
        s.transcript(chat["id"]).add({"type": "user", "text": "a secret"})
        uploads = home / "desktop" / "uploads" / chat["id"]
        uploads.mkdir(parents=True)
        (uploads / "x.png").write_bytes(b"x")
    s.delete(gone["id"])
    s.delete(gone["id"])  # a second window pressing the same button
    s.delete("never was")
    assert [r["id"] for r in store.Store().rows()] == [kept["id"]]
    assert not s.transcript_path(gone["id"]).exists() and s.transcript_path(kept["id"]).exists()
    assert [p.name for p in (home / "desktop" / "uploads").iterdir()] == [kept["id"]]
    # What the model remembered goes too.
    assert store.thread_events(str(s.workspace()), gone["thread_id"]) == []
    assert len(store.thread_events(str(s.workspace()), kept["thread_id"])) == 1


def test_deleting_a_code_chat_leaves_the_session_to_the_terminal(project):
    s = store.Store()
    chat = s.create("code", str(project), {})
    save_thread(project, chat["thread_id"], [HumanMessage("fix it")])
    sessions.record(project, chat["thread_id"], "fix it")
    assert s.terminal_sessions(str(project)) == []
    s.delete(chat["id"])
    assert [r["thread_id"] for r in s.terminal_sessions(str(project))] == [chat["thread_id"]]
    assert store.thread_events(str(project), chat["thread_id"]) == [{"type": "user", "text": "fix it"}]


# ------------------------------------------------------------ projects


def test_projects_are_listed_once_latest_first(tmp_path):
    s = store.Store()
    a, b = tmp_path / "a", tmp_path / "b ü"
    a.mkdir()
    b.mkdir()
    s.add_project(str(a))
    s.add_project(str(b))
    root = s.add_project(str(a / ".." / "a"))
    assert root == str(a.resolve())
    assert store.Store().prefs["projects"] == [root, str(b.resolve())]
    s.remove_project(root)
    s.remove_project("/never/added")
    assert store.Store().prefs["projects"] == [str(b.resolve())]


def test_a_project_has_to_be_a_folder(tmp_path):
    (tmp_path / "file").write_text("")
    s = store.Store()
    for path in (tmp_path / "file", tmp_path / "missing"):
        with pytest.raises(ValueError, match="not a folder"):
            s.add_project(str(path))
    assert "projects" not in s.prefs


# ------------------------------------------------------------ sessions from the terminal


def save_thread(cwd, thread_id, messages):
    """Checkpoint a conversation the way an agent run would."""
    from deepagents.graph import DeepAgentState
    from langgraph.graph import START, StateGraph

    graph = StateGraph(DeepAgentState)
    graph.add_node("model", lambda state: {})
    graph.add_edge(START, "model")
    saver, durable = sessions.make_checkpointer(cwd)
    assert durable
    try:
        graph.compile(checkpointer=saver).invoke({"messages": messages}, {"configurable": {"thread_id": thread_id}})
    finally:
        saver.conn.close()


def test_looking_for_sessions_leaves_no_trace_in_a_folder(project):
    assert store.Store().terminal_sessions(str(project)) == []
    assert list(project.iterdir()) == []


def test_damaged_session_rows_are_skipped(project):
    (project / ".loom").mkdir()
    index = project / ".loom" / "sessions.json"
    index.write_text(json.dumps([1, {"title": "no thread"}, {"thread_id": "t-old", "updated": "2026-01-01"},
                                 {"thread_id": "t-new", "updated": "2026-02-01", "title": "x", "secret": 1}]))
    rows = store.Store().terminal_sessions(str(project))
    assert [r["thread_id"] for r in rows] == ["t-new", "t-old"]
    assert rows[0] == {"thread_id": "t-new", "title": "x", "updated": "2026-02-01", "turns": ""}
    index.write_text("[{")
    assert store.Store().terminal_sessions(str(project)) == []


def test_an_imported_session_shows_what_was_typed_and_done(project):
    typed = "rename  the\nfield"
    save_thread(project, "t-1", [
        HumanMessage(f"[Project root]\n/x\n\n[Repo map]\nrename.py\n\n{typed}"),
        AIMessage("", tool_calls=[
            {"name": "execute", "args": {"command": "ls\npwd", "timeout": 5}, "id": "c1"},
            {"name": "write_todos", "args": {"todos": []}, "id": "c2"},
        ]),
        ToolMessage("y" * 20_000, tool_call_id="c1", name="execute"),
        ToolMessage("nope", tool_call_id="c2", name="write_todos", status="error"),
        AIMessage([{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Fertig ✓"}]),
    ])
    sessions.record(project, "t-1", typed)
    s = store.Store()
    chat = s.open_terminal_session(str(project), "t-1", {"mode": "default"})
    assert (chat["kind"], chat["thread_id"], chat["title"], chat["started"]) == ("code", "t-1", "rename the field", True)

    events = store.Store().transcript(chat["id"]).events
    assert [e["type"] for e in events] == ["user", "tool", "tool", "tool_result", "tool_result", "text"]
    assert events[0]["text"] == typed
    assert (events[1]["brief"], events[1]["args"]) == ("ls", {"command": "ls\npwd", "timeout": "5"})
    assert events[2]["brief"] == ""
    assert events[3]["truncated"] and len(events[3]["text"]) < 20_000 and not events[3]["error"]
    assert events[4]["error"] and not events[4]["truncated"]
    assert events[5]["delta"] == "Fertig ✓"

    # It is one conversation now: not offered a second time.
    assert s.terminal_sessions(str(project)) == []
    with pytest.raises(ValueError, match="no such session"):
        s.open_terminal_session(str(project), "t-1", {})


def test_a_listed_session_whose_history_is_gone_opens_empty(project):
    sessions.record(project, "t-1", "hello")
    s = store.Store()
    chat = s.open_terminal_session(str(project), "t-1", {})
    assert s.transcript(chat["id"]).events == []


# ------------------------------------------------------------ what the user typed


@pytest.mark.parametrize("prefix", [
    "[Project root]\n/x", "[Project memory — LOOM.md]\nrules\n\nmore rules", "[Repo map]\na.py",
    "[Summary of the compacted earlier conversation]\nwe did things",
    "[Project root]\n/x\n\n[Project memory — A.md]\nfix the login\n\n[Repo map]\na.py",
])
@pytest.mark.parametrize("typed", [
    "fix the login", "fix  the\tlogin\n\nit breaks\n\nsince Monday", "  \n fix the login  ", "¿por qué? (a+b)* [x]",
    "修复 登录 🎉", "ok", "x" * 200 + "\n\nlong",
])
def test_the_typed_message_is_found_behind_its_context(tmp_path, prefix, typed):
    sessions.record(tmp_path, "t", typed)
    title = sessions.load_index(tmp_path)[0]["title"]
    assert store._typed(f"{prefix}\n\n{typed}", title).strip() == typed.strip()


def test_a_message_without_context_is_left_alone():
    for typed in ("plain", "", "[Repo] map\n\nsecond", "see [Project root]\n\nsecond"):
        assert store._typed(typed, "second") == typed


def test_without_a_title_the_last_paragraph_has_to_do():
    assert store._typed("[Repo map]\na.py\n\nfix it", "") == "fix it"
    assert store._typed("[Repo map]\na.py\n\nfix it", "something else entirely") == "fix it"


def test_a_resumed_sessions_later_message_is_shown_whole(project):
    # `loom -r` sends the project root again with its first message.
    save_thread(project, "t-1", [HumanMessage("start here"), AIMessage("ok"),
                                 HumanMessage("[Project root]\n/x\n\nnow this\n\nand also that")])
    events = store.thread_events(str(project), "t-1", "start here")
    assert events[-1]["text"] == "now this\n\nand also that"
