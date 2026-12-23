"""Direct orchestration: a local orchestrator holds the tools itself.

A local orchestrator is the same model as its subagents, so routing every read,
edit and command through a delegation buys no judgment — only a lossy brief and
another model call. Measured on Terminal-Bench 2.1 with every role on one local
Splash model: the delegating orchestrator spent 4–8K reasoning tokens writing
each brief and its subagents re-discovered the environment from scratch, and it
finished neither of its first two tasks inside 15 minutes; opencode, one agent
with the tools, solved one in 4.5.
"""

from __future__ import annotations

import pytest

pytest.importorskip("deepagents")

from loom.core import ollama
from loom.core.config import LoomConfig
from loom.core.ollama import OllamaStatus
from loom.core.settings import Settings
from tests.test_deepagents_070 import ROLES, _capture, _fs_tools, _mw_names


@pytest.fixture(autouse=True)
def _stub_ollama(monkeypatch):
    monkeypatch.setattr(
        ollama, "status", lambda cfg: OllamaStatus(True, True, ["qwen3:4b", "qwen3:14b"], "http://x")
    )


def _build(monkeypatch, *, orchestrator="ollama/qwen3:14b", orchestration="auto", **mode):
    import tests.test_deepagents_070 as base

    def settings(**kw):
        return Settings(
            models=LoomConfig(
                orchestrator=orchestrator,
                subagents={n: "ollama/qwen3:4b" for n in ROLES},
                orchestration=orchestration,
                advisor="ollama/qwen3:14b",
                escalation_model="ollama/qwen3:14b",
            )
        )

    monkeypatch.setattr(base, "_settings", settings)
    return _capture(monkeypatch)(**mode)


def test_auto_goes_direct_for_a_local_orchestrator(monkeypatch):
    bundle, main, _subs = _build(monkeypatch)
    assert bundle.direct is True
    assert _fs_tools(main) == {"ls", "read_file", "glob", "grep", "write_file", "edit_file", "execute"}
    assert "DelegationReminder" not in _mw_names(main)
    assert "You do the work yourself" in main["system_prompt"]
    # The fleet is still there for what isolation is for.
    assert "`task(" in main["system_prompt"]


def test_auto_delegates_for_a_cloud_orchestrator():
    config = LoomConfig(orchestrator="claude-sonnet-5")
    assert config.orchestrates_directly("claude-sonnet-5") is False
    assert config.orchestrates_directly("splash/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M") is True


def test_delegate_can_be_forced_for_a_local_orchestrator(monkeypatch):
    bundle, main, _subs = _build(monkeypatch, orchestration="delegate")
    assert bundle.direct is False
    assert _fs_tools(main) == {"read_file"}


def test_direct_can_be_forced_for_a_cloud_orchestrator():
    assert LoomConfig(orchestration="direct").orchestrates_directly("claude-sonnet-5") is True


def test_an_unknown_orchestration_is_rejected():
    with pytest.raises(ValueError):
        LoomConfig(orchestration="solo")


def test_plan_mode_keeps_a_direct_orchestrator_read_only(monkeypatch):
    bundle, main, _subs = _build(monkeypatch, plan=True)
    assert bundle.direct is True
    assert _fs_tools(main) == {"ls", "read_file", "glob", "grep"}
    assert "PLAN MODE" in main["system_prompt"]


def test_airgap_never_goes_direct(monkeypatch):
    bundle, main, _subs = _build(monkeypatch, orchestration="direct", airgap=True)
    assert bundle.direct is False
    assert "You do the work yourself" not in main["system_prompt"]


def test_a_headless_run_is_told_nobody_will_answer(monkeypatch):
    _bundle, main, _subs = _build(monkeypatch, headless=True)
    assert "NON-INTERACTIVE RUN" in main["system_prompt"]
    _bundle, main, _subs = _build(monkeypatch)
    assert "NON-INTERACTIVE RUN" not in main["system_prompt"]


def test_the_direct_orchestrator_is_still_gated_by_policy(monkeypatch):
    _bundle, main, _subs = _build(monkeypatch)
    names = _mw_names(main)
    assert "PolicyMiddleware" in names and "ToolErrorGuard" in names


# ---------------------------------------------------------------------------
# ReadWindow: a read with no `limit` reads a window sized to the model
# ---------------------------------------------------------------------------


def test_read_window_scales_with_the_context_window():
    from loom.middleware.read_window import read_window_lines

    assert read_window_lines(262_144) == 2000
    assert read_window_lines(32_768) == 341
    assert read_window_lines(4_096) == 100


def test_read_window_fills_in_only_a_missing_limit():
    from types import SimpleNamespace

    from loom.middleware.read_window import ReadWindow

    seen = []

    class Req(SimpleNamespace):
        def override(self, **kw):
            return Req(**{**self.__dict__, **kw})

    mw = ReadWindow(2000)
    for args in ({"file_path": "/a.py"}, {"file_path": "/a.py", "limit": 50}):
        mw.wrap_tool_call(Req(tool_call={"name": "read_file", "args": args, "id": "1"}), lambda r: seen.append(r.tool_call["args"]))
    mw.wrap_tool_call(Req(tool_call={"name": "grep", "args": {"pattern": "x"}, "id": "2"}), lambda r: seen.append(r.tool_call["args"]))
    assert seen == [{"file_path": "/a.py", "limit": 2000}, {"file_path": "/a.py", "limit": 50}, {"pattern": "x"}]


def test_the_read_description_states_the_real_default():
    from loom.middleware.read_window import read_file_description

    text = read_file_description(2000)
    assert "up to 2000 lines" in text and "up to 100 lines" not in text


def test_direct_orchestrator_and_subagents_get_a_read_window(monkeypatch):
    _bundle, main, subs = _build(monkeypatch)
    assert "ReadWindow" in _mw_names(main)
    assert "ReadWindow" in _mw_names(subs["explorer"])


def test_a_delegating_orchestrator_keeps_short_reads(monkeypatch):
    _bundle, main, _subs = _build(monkeypatch, orchestration="delegate")
    assert "ReadWindow" not in _mw_names(main)


def _read(lines, start=1):
    from deepagents.backends.utils import format_content_with_line_numbers
    from langchain_core.messages import ToolMessage

    return ToolMessage(content=format_content_with_line_numbers(lines, start_line=start), tool_call_id="1", name="read_file")


def test_a_default_read_stops_at_50kb_on_a_line_boundary():
    from loom.middleware.read_window import MAX_CHARS, ReadWindow

    gcode = [f"G1 X{i}.123 Y{i * 2}.456 E{i}.0001 F1800" for i in range(2000)]
    out = ReadWindow(2000)._fit(_read(gcode)).content
    body, note = out.rsplit("\n\n", 1)
    assert len(body) <= MAX_CHARS
    last = int(body.rsplit("\n", 1)[-1].split()[0])
    assert body.rsplit("\n", 1)[-1].endswith(gcode[last - 1])  # a whole line
    assert f"lines 1–{last} shown" in note and f"offset={last}" in note


def test_a_default_read_that_fills_the_window_says_the_file_may_go_on():
    from loom.middleware.read_window import ReadWindow

    out = ReadWindow(100)._fit(_read([f"line {i}" for i in range(100)], start=201)).content
    assert out.endswith("[Lines 201–300 shown; the file may go on. Read on with offset=300.]")
    short = _read(["a", "b"])
    assert ReadWindow(100)._fit(short).content == short.content


def test_only_a_read_loom_widened_is_capped():
    from types import SimpleNamespace

    from loom.middleware.read_window import ReadWindow

    class Req(SimpleNamespace):
        def override(self, **kw):
            return Req(**{**self.__dict__, **kw})

    big = _read([f"x = {i}" * 40 for i in range(2000)])
    mw = ReadWindow(2000)
    asked = Req(tool_call={"name": "read_file", "args": {"file_path": "/a", "limit": 2000}, "id": "1"})
    assert mw.wrap_tool_call(asked, lambda r: big).content == big.content
    default = Req(tool_call={"name": "read_file", "args": {"file_path": "/a"}, "id": "1"})
    assert "Read stopped at 50 KB" in mw.wrap_tool_call(default, lambda r: big).content


def test_status_and_cost_name_the_orchestration_design():
    from types import SimpleNamespace

    from loom.ui import slash

    def session(direct, setting="auto", airgap=False, built=True, orchestrator="ollama/qwen3:14b"):
        return SimpleNamespace(
            bundle=SimpleNamespace(direct=direct) if built else None,
            settings=SimpleNamespace(models=LoomConfig(orchestrator=orchestrator, orchestration=setting)),
            airgap=airgap,
        )

    assert slash._orchestration_note(session(True)).startswith("direct") and "auto: local" in slash._orchestration_note(session(True))
    assert "auto: cloud" in slash._orchestration_note(session(False))
    assert "auto" not in slash._orchestration_note(session(False, setting="delegate"))
    assert "auto: cloud" not in slash._orchestration_note(session(False, airgap=True))
    # Before the first turn builds anything, /status predicts from the config.
    assert slash._orchestration_note(session(None, built=False)).startswith("direct")
    assert slash._orchestration_note(session(None, built=False, orchestrator="claude-sonnet-5")).startswith("delegate")
    assert slash._orchestration_note(session(None, built=False, airgap=True)).startswith("delegate")
    assert "reads and edits itself" in slash._direct_reads_note(session(True))


def test_the_direct_prompt_warns_against_unasked_dependencies():
    from loom.core.orchestrator import direct_system_prompt

    text = direct_system_prompt(consult=False)
    assert "dependency nobody asked for" in text and "*verify*" in text


def test_the_direct_prompt_keeps_a_working_deliverable_in_place():
    from loom.core.orchestrator import direct_system_prompt

    text = direct_system_prompt(consult=False)
    assert "as soon as a first version" in text and "cut short" in text
    # A speed-up task tempts the model to benchmark before it delivers.
    assert "before you benchmark" in text


def test_a_local_orchestrator_is_not_offered_a_todo_list(monkeypatch):
    """It rewrote the list in calls of their own: 13% of all it wrote."""
    from loom.core.orchestrator import direct_system_prompt

    assert "write_todos" not in direct_system_prompt(consult=False, todos=False)
    assert "`write_todos`" in direct_system_prompt(consult=True)

    _bundle, main, _subs = _build(monkeypatch)
    assert "TodoListMiddleware" not in _mw_names(main)
    assert "write_todos" not in main["system_prompt"]
