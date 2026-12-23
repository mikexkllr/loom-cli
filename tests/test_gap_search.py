"""web_search answers the model in words, whatever the search API does."""

import httpx
import pytest

pytest.importorskip("langchain_core")

from loom.tools import search


@pytest.fixture
def tavily(monkeypatch):
    monkeypatch.setenv("LOOM_SEARCH_API_KEY", "tvly-secret")
    state = {"reply": httpx.Response(200, json={}), "requests": []}

    def handler(request):
        state["requests"].append(request)
        if isinstance(state["reply"], Exception):
            raise state["reply"]
        return state["reply"]

    monkeypatch.setattr(search.httpx, "post", httpx.Client(transport=httpx.MockTransport(handler)).post)
    return state


def test_without_a_key_nothing_leaves_the_machine(monkeypatch, tavily):
    monkeypatch.delenv("LOOM_SEARCH_API_KEY")
    assert "disabled" in search.web_search.invoke({"query": "internal codename"})
    assert tavily["requests"] == []


def test_results_are_capped_in_number_and_length(tavily):
    tavily["reply"] = httpx.Response(
        200, json={"results": [{"title": f"T{i}", "url": f"https://e.x/{i}", "content": "c" * 5000} for i in range(9)]}
    )
    out = search.web_search.invoke({"query": "q", "max_results": 2})
    assert "T0 (https://e.x/0)" in out and "T1" in out and "T2" not in out
    assert len(out) < 1000


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ConnectError("offline"),
        httpx.ReadTimeout("slow"),
        httpx.Response(401, json={"error": "bad key"}),
        httpx.Response(200, text="<html>captive portal</html>"),
    ],
    ids=["offline", "timeout", "401", "html"],
)
def test_a_failing_search_is_an_error_message_without_the_key(tavily, reply):
    tavily["reply"] = reply
    out = search.web_search.invoke({"query": "q"})
    assert out.startswith("error: web_search failed") and "tvly-secret" not in out


def test_no_hits_says_so(tavily):
    tavily["reply"] = httpx.Response(200, json={"results": []})
    assert search.web_search.invoke({"query": "q"}) == "(no results)"


def test_a_result_without_a_snippet_does_not_lose_the_others(tavily):
    tavily["reply"] = httpx.Response(
        200, json={"results": [{"title": "A", "url": "u", "content": None}, {"title": "B", "url": "v", "content": "x"}]}
    )
    assert "B (v)" in search.web_search.invoke({"query": "q"})
