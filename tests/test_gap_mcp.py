"""MCPManager with real event loop and threads, and a fake MCP client: a server
that fails, hangs or dies costs its own tools and nothing else."""

import asyncio
import contextlib
import threading

import pytest

pytest.importorskip("langchain_mcp_adapters")

from langchain_core.tools import StructuredTool

from loom.core import mcp
from loom.core.settings import MCPServer, Settings


@pytest.fixture
def servers(monkeypatch):
    """Behaviour per server name: a list of tool names, an exception, or "hang"."""
    state = {"behaviour": {}, "opened": [], "closed": [], "threads": set()}

    class _Client:
        def __init__(self, connections):
            state["connections"] = connections

        @contextlib.asynccontextmanager
        async def session(self, name):
            behaviour = state["behaviour"][name]
            if behaviour == "hang":
                await asyncio.Event().wait()
            if isinstance(behaviour, Exception):
                raise behaviour
            state["opened"].append(name)
            try:
                yield name
            finally:
                state["closed"].append(name)

    async def load(session):
        def make(tool_name):
            async def call(text: str = "") -> str:
                state["threads"].add(threading.current_thread().name)
                if text == "die":
                    raise ConnectionError("browser closed")
                return f"{session}:{text}"

            return StructuredTool.from_function(coroutine=call, name=tool_name, description="d")

        return [make(t) for t in state["behaviour"][session]]

    monkeypatch.setattr("langchain_mcp_adapters.client.MultiServerMCPClient", _Client)
    monkeypatch.setattr("langchain_mcp_adapters.tools.load_mcp_tools", load)
    monkeypatch.setattr(mcp, "_manager", None)
    yield state
    mcp.shutdown_mcp()


def _settings(**servers):
    return Settings(mcp_servers=servers)


def _stdio(**kw):
    return MCPServer(transport="stdio", command="fake", **kw)


def test_a_server_that_fails_costs_only_its_own_tools(servers):
    servers["behaviour"] = {"bad": FileNotFoundError("npx"), "good": ["browser_click"]}
    settings = _settings(bad=_stdio(), good=_stdio(), off=_stdio(enabled=False))
    tools = mcp.get_mcp_tools(settings)
    assert [t.name for t in tools] == ["browser_click"]
    assert tools[0].invoke({"text": "hi"}) == "good:hi"
    states = {r["name"]: r["state"] for r in mcp.mcp_status(settings)}
    assert states == {"bad": "failed: FileNotFoundError: npx", "good": "connected", "off": "disabled"}
    assert mcp.mcp_errors() == {"bad": "FileNotFoundError: npx"}


def test_one_session_serves_every_call_until_shutdown(servers):
    """A session per call would open a fresh browser for every click."""
    servers["behaviour"] = {"web": ["a", "b"]}
    settings = _settings(web=_stdio())
    a, b = mcp.get_mcp_tools(settings)
    a.invoke({"text": "1"})
    b.invoke({"text": "2"})
    assert asyncio.run(a.ainvoke({"text": "3"})) == "web:3"  # from another loop
    assert mcp.get_mcp_tools(settings) == [a, b]
    assert servers["opened"] == ["web"] and servers["closed"] == []
    assert servers["threads"] == {"loom-mcp"}
    mcp.shutdown_mcp()
    assert servers["closed"] == ["web"]
    mcp.shutdown_mcp()  # idempotent
    mcp.get_mcp_tools(settings)  # /graphify on restarts it like this
    assert servers["opened"] == ["web", "web"]


def test_a_tool_that_raises_leaves_the_session_usable(servers):
    servers["behaviour"] = {"web": ["a"]}
    (tool,) = mcp.get_mcp_tools(_settings(web=_stdio()))
    with pytest.raises(ConnectionError):
        tool.invoke({"text": "die"})
    assert tool.invoke({"text": "again"}) == "web:again"


def test_a_tool_call_that_hangs_times_out(servers):
    servers["behaviour"] = {"web": ["a"]}
    mcp.get_mcp_tools(_settings(web=_stdio()))
    loop, release, finished = mcp._manager._loop, asyncio.Event(), threading.Event()

    async def wait(text: str) -> str:
        await release.wait()
        finished.set()
        return "late"

    slow = StructuredTool.from_function(coroutine=wait, name="slow", description="d")
    with pytest.raises(TimeoutError):
        mcp.wrap_async_tool(slow, loop, timeout=0.05).invoke({"text": "x"})
    loop.call_soon_threadsafe(release.set)
    assert finished.wait(5)


def test_servers_that_never_come_up_do_not_hold_the_session(servers, monkeypatch):
    monkeypatch.setattr(mcp, "_STARTUP_TIMEOUT", 0.05)
    servers["behaviour"] = {"stuck": "hang"}
    assert mcp.get_mcp_tools(_settings(stuck=_stdio())) == []
    assert "did not come up" in mcp.mcp_errors()["*"]
    loop, runner = mcp._manager._loop, mcp._manager._runner_future
    loop.call_soon_threadsafe(runner.cancel)


def test_nothing_starts_when_every_server_is_disabled(servers):
    mcp.start_in_background(_settings(web=_stdio(enabled=False)))
    assert mcp._manager is None
    assert not [t for t in threading.enumerate() if t.name == "loom-mcp-start"]


def test_connections_carry_env_args_and_url(servers):
    manager = mcp.MCPManager({
        "a": _stdio(args=["-y", "x"], env={"K": "v"}),
        "b": MCPServer(transport="streamable_http", url="http://localhost:9/mcp"),
    })
    made = manager._connections()
    assert made["a"] == {"transport": "stdio", "command": "fake", "args": ["-y", "x"], "env": {"K": "v"}}
    assert made["b"] == {"transport": "streamable_http", "url": "http://localhost:9/mcp"}
