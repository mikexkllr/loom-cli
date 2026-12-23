"""`effort`, and a Splash model's reasoning surviving the trip both ways."""

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from typer.testing import CliRunner

from loom import __version__
from loom.cli.main import app
from loom.core import model_router as mr
from loom.core import settings as st
from loom.core import splash
from loom.core.config import LoomConfig
from loom.ui import slash
from loom.ui.repl import Session

SPLASH = "splash/x/y:Q4"


def _payload(model):
    return model._get_request_payload([HumanMessage("hi")])


def test_effort_reaches_a_splash_request_and_is_absent_by_default(monkeypatch):
    monkeypatch.setattr(splash, "usual_effort", lambda *a: "")  # not whatever this machine serves
    assert "reasoning_effort" not in _payload(mr.build_model(SPLASH, LoomConfig()))
    assert _payload(mr.build_model(SPLASH, LoomConfig(effort="low")))["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    ("reasoning", "sent"),
    [({"efforts": ["low", "high", "xhigh"], "default": "xhigh"}, "high"),
     ({"efforts": ["low", "medium", "high"], "default": "medium"}, None),
     (None, None)],
)
def test_a_splash_model_does_not_think_at_its_maximum_unasked(monkeypatch, reasoning, sent):
    listing = {"data": [{"id": "x/y:Q4", "reasoning": reasoning}]}
    monkeypatch.setattr(splash.httpx, "get", lambda url, **k: httpx.Response(
        200, json=listing, request=httpx.Request("GET", url)))
    assert _payload(splash.chat_model("x/y:Q4", "http://127.0.0.1:1")).get("reasoning_effort") == sent
    asked = splash.chat_model("x/y:Q4", "http://127.0.0.1:1", "xhigh")
    assert _payload(asked)["reasoning_effort"] == "xhigh"


def test_effort_none_turns_ollama_thinking_off_and_levels_leave_it_alone():
    assert mr.build_model("ollama/q:4b", LoomConfig(effort="none")).reasoning is False
    assert mr.build_model("ollama/q:4b", LoomConfig(effort="high")).reasoning is None


def test_an_unknown_effort_is_refused():
    with pytest.raises(ValueError, match="effort must be one of"):
        LoomConfig(effort="maximal")
    assert LoomConfig(effort="default").effort == ""


def test_splash_reasoning_is_shown_and_sent_back():
    model = mr.build_model(SPLASH, LoomConfig())
    out = model._convert_chunk_to_generation_chunk(
        {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "look first"}}]},
        AIMessageChunk, None,
    )
    assert Session._chunk_parts(out.message) == ("", "look first")
    call = {"name": "ls", "args": {}, "id": "1"}
    sent = model._get_request_payload(
        [HumanMessage("hi"),
         AIMessage("", tool_calls=[call], additional_kwargs={"reasoning_content": "look first"})]
    )["messages"]
    assert sent[1]["reasoning_content"] == "look first"
    assert "reasoning_content" not in sent[0]


def test_slash_effort_lasts_through_a_settings_reload(tmp_path):
    s = Session(st.load_settings(tmp_path), cwd=str(tmp_path))
    slash.dispatch(s, "/effort low")
    s.reload_settings()
    assert s.settings.models.effort == "low"
    slash.dispatch(s, "/effort nonsense")
    assert s.settings.models.effort == "low"
    slash.dispatch(s, "/effort default")
    assert s.settings.models.effort == ""


def test_version_flag():
    out = CliRunner().invoke(app, ["--version"])
    assert out.exit_code == 0 and __version__ in out.output
