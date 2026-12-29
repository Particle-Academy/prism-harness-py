"""A session keeps its mode when its short-lived state is gone, until the mode is
switched or forgotten. The tools count their own runs.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import Context
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

_MODES: dict[str, dict[str, Any]] = {
    "careful": {"tools": ["pay"], "requires_approval": ["pay"]},
    "free": {"tools": ["pay"], "requires_approval": []},
    "reader": {"tools": ["look"], "requires_approval": []},
}


class _Tool:
    def __init__(self, name: str, ran: list[str]) -> None:
        self.name = name
        self._ran = ran

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._ran.append(self.name)
        return f"{self.name} done"


class _Memory(H.MemorySessionStore):
    broken = False

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if self.broken:
            raise OSError("the store is down")
        super().put(key, payload, ttl_seconds)

    def forget(self, key: str) -> None:
        if self.broken:
            raise OSError("the store is down")
        super().forget(key)


class _Files(H.FileSessionStore):
    """Can fail for the kept mode, or not know it, or let another worker go first."""

    broken = False
    ignores = False
    before_the_lock: Callable[[], object] | None = None

    def get(self, key: str) -> dict[str, Any] | None:
        self._look(key)
        return super().get(key)

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._look(key)
        if not (self.ignores and key.endswith(":mode")):
            super().put(key, payload, ttl_seconds)

    def with_lock(
        self,
        key: str,
        callback: Callable[[], Any],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> Any:
        if key.endswith(":mode") and self.before_the_lock is not None:
            meanwhile, self.before_the_lock = self.before_the_lock, None
            meanwhile()
        return super().with_lock(key, callback, ttl_seconds, wait_seconds)

    def _look(self, key: str) -> None:
        if self.broken and key.endswith(":mode"):
            raise OSError("the store is down")


class _App:
    def __init__(self, folder: Path) -> None:
        self.ran: list[str] = []
        self.requests = 0
        self.calls = False
        self.while_answering: Callable[[], object] = lambda: None
        self.memory, self.files = _Memory(), _Files(str(folder))
        self._harness = H.PrismHarness(
            drivers={"memory": lambda: self.memory, "files": lambda: self.files},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def session(self, agent: str | None = None) -> H.Session:
        harness: Any = self._harness if agent is None else self._harness.for_agent(agent)
        session: H.Session = harness.for_(H.Participant("User", 1)).session("support")
        return session

    def lose(self, agent: str | None = None) -> None:
        """What an eviction, a deploy or the end of its time does to the state."""
        self.memory.forget(f"{self.session(agent).key()}:ephemeral")

    def send(
        self, prompt: str, default: str, calls: bool = False, without: str = ""
    ) -> H.AgentResponse:
        self.calls = calls
        tools = H.ToolRegistry()
        for name in ("pay", "look"):
            tools.register(_Tool(name, self.ran))
        modes = {name: mode for name, mode in _MODES.items() if name != without}
        registry = H.ModeRegistry({"default": default, "modes": modes})
        return H.AgentRuntime(client=self._client, modes=registry, tools=tools).send(
            self.session(), prompt
        )

    def _client(self, _request: Any) -> H.LlmResponse:
        self.requests += 1
        self.while_answering()
        if not self.calls:
            return H.LlmResponse(text="done", finish_reason="stop")
        self.calls = False
        call = H.LlmToolCall(f"call_{self.requests}", "pay", {})
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])


@pytest.fixture
def app(tmp_path: Path) -> _App:
    return _App(tmp_path)


def _asked(response: H.AgentResponse) -> list[str]:
    return [request.tool for request in response.pending_approvals]


def test_a_new_message_still_asks_in_the_mode_that_was_set(app: _App) -> None:
    app.session().using_mode("careful")
    app.lose()
    response = app.send("go", default="free", calls=True)

    assert (app.ran, _asked(response)) == ([], ["pay"])


def test_an_approved_call_runs_once_in_the_mode_that_asked(app: _App) -> None:
    app.session().using_mode("careful")
    asked = app.send("go", default="reader", calls=True).pending_approvals[0]
    H.record_approval(app.session(), asked.id, True)
    app.lose()
    app.send("", default="reader")
    app.send("", default="reader")

    assert app.ran == ["pay"]


@pytest.mark.parametrize("agent", [None, "support"])
def test_the_mode_alone_is_kept(app: _App, agent: str | None) -> None:
    app.session(agent).using_mode("careful").using_provider("openai").using_model("m")
    app.lose(agent)
    after = app.session(agent)

    assert (after.mode(), after.provider(), after.model()) == ("careful", None, None)


def test_a_chat_of_an_earlier_version_is_covered_after_one_turn(app: _App) -> None:
    app.memory.put(f"{app.session().key()}:ephemeral", {"mode": "careful"})
    app.send("hello", default="free")
    app.lose()
    response = app.send("go", default="free", calls=True)

    assert (app.ran, _asked(response)) == ([], ["pay"])


def test_a_switch_during_a_run_is_the_mode_that_is_kept(app: _App) -> None:
    app.session().using_mode("free")
    app.while_answering = lambda: app.session().using_mode("careful")
    app.send("hello", default="free")
    app.lose()

    assert app.session().mode() == "careful"


def test_the_copy_at_the_start_of_a_run_does_not_undo_a_switch(app: _App) -> None:
    app.memory.put(f"{app.session().key()}:ephemeral", {"mode": "free"})
    switched: list[str | None] = []

    def switch() -> None:
        # Another worker, which holds none of this run's locks.
        Context().run(lambda: app.session().using_mode("careful"))
        switched.append(app.session().mode())

    app.files.before_the_lock = switch
    app.send("hello", default="free")
    assert switched == ["careful"]
    app.lose()

    assert app.session().mode() == "careful"


@pytest.mark.parametrize("half", ["durable", "control-short-lived"])
def test_a_mode_that_cannot_be_written_twice_is_an_error(app: _App, half: str) -> None:
    # The kept copy is written first, and it counts once it is there.
    counts = "free" if half == "durable" else "careful"
    app.session().using_mode("free")
    store: Any = app.files if half == "durable" else app.memory
    store.broken = True
    said = None
    try:
        app.session().using_mode("careful")
    except OSError as error:
        said = str(error)
    store.broken = False

    assert (said, app.session().mode()) == ("the store is down", counts)


@pytest.mark.parametrize("first", ["free", "careful"])
def test_after_a_switch_that_failed_halfway_the_mode_can_be_set_again(
    app: _App, first: str
) -> None:
    second = "careful" if first == "free" else "free"
    app.session().using_mode(first)
    app.memory.broken = True
    with pytest.raises(OSError, match="the store is down"):
        app.session().using_mode(second)
    app.memory.broken = False
    # The new mode is kept already, so it counts.
    assert app.session().mode() == second

    app.session().using_mode(first)
    assert app.session().mode() == first
    response = app.send("go", default=second, calls=True)
    assert (app.ran, _asked(response)) == ((["pay"], []) if first == "free" else ([], ["pay"]))
    app.lose()
    assert app.session().mode() == first


@pytest.mark.parametrize("again", [False, True], ids=["once", "again"])
def test_after_a_forget_that_failed_halfway_the_default_mode_counts(app: _App, again: bool) -> None:
    app.session().using_mode("free")
    app.memory.broken = True
    with pytest.raises(OSError, match="the store is down"):
        app.session().forget()
    app.memory.broken = False
    if again:
        app.session().forget()

    assert app.session().mode() is None
    response = app.send("go", default="careful", calls=True)
    assert (app.ran, _asked(response)) == ([], ["pay"])


def test_a_forget_that_failed_at_the_first_write_changes_nothing(app: _App) -> None:
    app.session().using_mode("careful").using_model("the-model")
    app.files.broken = True
    with pytest.raises(OSError, match="the store is down"):
        app.session().forget()
    app.files.broken = False

    assert (app.session().mode(), app.session().model()) == ("careful", "the-model")
    response = app.send("go", default="free", calls=True)
    assert (app.ran, _asked(response)) == ([], ["pay"])

    app.session().forget()
    assert (app.session().mode(), app.session().model()) == (None, None)


def test_a_turn_fails_when_the_kept_mode_cannot_be_read(app: _App) -> None:
    app.session().using_mode("careful")
    app.lose()
    app.files.broken = True
    said = None
    try:
        app.send("go", default="free", calls=True)
    except OSError as error:
        said = str(error)

    assert (said, app.requests, app.ran) == ("the store is down", 0, [])


def test_a_kept_mode_that_is_gone_from_the_app_is_not_the_default(app: _App) -> None:
    app.session().using_mode("careful")
    app.lose()
    code = None
    try:
        app.send("go", default="free", calls=True, without="careful")
    except H.HarnessError as error:
        code = error.code

    assert (code, app.requests, app.ran) == ("mode_not_configured", 0, [])


@pytest.mark.parametrize("lost", [False, True])
def test_control_forget_goes_back_to_the_default(app: _App, lost: bool) -> None:
    app.session().using_mode("careful")
    if lost:
        app.lose()
    app.session().forget()
    app.send("go", default="free", calls=True)

    assert (app.session().mode(), app.ran) == (None, ["pay"])


def test_control_a_store_that_does_not_know_the_new_key_still_works(app: _App) -> None:
    app.files.ignores = True
    app.session().using_mode("careful")
    response = app.send("go", default="free", calls=True)

    assert (app.ran, _asked(response)) == ([], ["pay"])
