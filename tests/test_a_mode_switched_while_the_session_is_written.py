"""Another worker switches or forgets the mode while a run, or the application, writes the
session. Judged on what ran, who was asked, and the mode the next turn uses.

The other worker acts right before a chosen write: at once when nobody holds the mode's
lock, else as soon as the lock is free. It acts in a context of its own, as another process
does, which holds none of this run's locks. No threads and no waiting.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import Context
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

_MODES: dict[str, dict[str, Any]] = {
    "careful": {"tools": ["pay", "look"], "requires_approval": ["pay"]},
    "free": {"tools": ["pay", "look"], "requires_approval": []},
    "reader": {"tools": ["look"], "requires_approval": []},
}
_SWITCHES = pytest.mark.parametrize(
    ("to", "asked"), [("careful", ["pay"]), ("reader", [])], ids=["asks", "without-the-tool"]
)


def _nothing() -> object:
    return None


class _Store(H.FileSessionStore):
    """Both halves of the session, and what the other worker does to it."""

    def __init__(self, folder: Path) -> None:
        super().__init__(str(folder))
        self.refuses = False
        #: What the other worker did without an error.
        self.done: list[object] = []
        self._inside: list[str] = []
        self._act: Callable[[], object] | None = None
        self._when: Callable[[dict[str, Any]], bool] = lambda _state: False
        self._later: Callable[[], object] | None = None

    def meanwhile(self, act: Callable[[], object], when: Callable[[dict[str, Any]], bool]) -> None:
        self._act = lambda: self.done.append(Context().run(act))
        self._when = when

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        act = self._act
        if act is not None and key.endswith(":ephemeral") and self._when(payload):
            self._act = None
            if any(held.endswith(":mode") for held in self._inside):
                self._later = act
            else:
                act()
        super().put(key, payload, ttl_seconds)

    def with_lock(
        self,
        key: str,
        callback: Callable[[], Any],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> Any:
        if self.refuses and key.endswith(":mode"):
            raise H.HarnessError.session_locked(key, wait_seconds)

        def run() -> Any:
            self._inside.append(key)
            try:
                return callback()
            finally:
                self._inside.remove(key)

        result = super().with_lock(key, run, ttl_seconds, wait_seconds)
        later = self._later
        if later is not None and key.endswith(":mode"):
            self._later = None
            later()
        return result


class _Tool:
    def __init__(self, name: str, app: _App) -> None:
        self.name = name
        self._app = app

    def handle(self, _arguments: dict[str, Any]) -> str:
        self._app.ran.append(self.name)
        if self.name == "pay":
            self._app.while_paying()
        return f"{self.name} done"


class _App:
    """Sends one message at a time. Every session is resolved afresh."""

    def __init__(self, folder: Path) -> None:
        self.ran: list[str] = []
        #: The mode of each model request, and the code of the last turn's error.
        self.used: list[str] = []
        self.error: str | None = None
        self.calls = False
        self.while_answering: Callable[[], object] = _nothing
        self.while_paying: Callable[[], object] = _nothing
        self.offer: Callable[[], object] = _nothing
        self.call: Callable[[], object] = _nothing
        self.store = _Store(folder)
        self._harness = H.PrismHarness(
            drivers={"files": lambda: self.store},
            stores={"ephemeral": "files", "durable": "files"},
        )

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def send(self, prompt: str, calls: bool = False) -> list[H.PendingApproval]:
        """The questions a person is asked after this turn."""
        self.calls, self.error = calls, None
        tools = H.ToolRegistry()
        for name in ("pay", "look"):
            tools.register(_Tool(name, self))
        runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry(
                {
                    "default": "careful",
                    "modes": {
                        name: {**mode, "system_prompt": name, "max_steps": 9}
                        for name, mode in _MODES.items()
                    },
                }
            ),
            tools=tools,
            authorizer=H.ToolAuthorizer(
                enabled=True,
                offer=lambda _session, _tool: self.offer() is None,
                call=lambda _session, _tool, _arguments: self.call() is None,
            ),
        )
        try:
            return list(runtime.send(self.session(), prompt).pending_approvals)
        except H.HarnessError as error:
            self.error = str(error.code)
            return []

    def pay(self) -> tuple[list[str], list[str], str]:
        """What ran, who is asked, and the mode used, once the model calls pay."""
        asked = [question.tool for question in self.send("go", calls=True)]
        return self.ran, asked, self.used[-1]

    def next_mode(self) -> str:
        self.send("next")
        return self.used[-1]

    def _client(self, request: H.LlmRequest) -> H.LlmResponse:
        self.used.append(str(request.system_prompt))
        self.while_answering()
        if not self.calls:
            return H.LlmResponse(text="done", finish_reason="stop")
        self.calls = False
        call = H.LlmToolCall(f"call_{len(self.used)}", "pay", {})
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])


@pytest.fixture
def app(tmp_path: Path) -> _App:
    app = _App(tmp_path)
    app.session().using_mode("free")
    return app


def _run_is(status: str) -> Callable[[dict[str, Any]], bool]:
    return lambda state: (state.get("run") or {}).get("status") == status


@_SWITCHES
def test_a_switch_at_the_start_of_a_run_stands(app: _App, to: str, asked: list[str]) -> None:
    app.store.meanwhile(lambda: app.session().using_mode(to), _run_is("running"))
    questions = app.send("go", calls=True)

    assert (len(app.store.done), app.session().mode()) == (1, to)
    assert (app.ran, [one.tool for one in questions], app.next_mode()) == ([], asked, to)


@_SWITCHES
def test_a_switch_at_the_end_of_a_run_stands(app: _App, to: str, asked: list[str]) -> None:
    app.store.meanwhile(lambda: app.session().using_mode(to), _run_is("completed"))
    app.send("hello")

    assert (len(app.store.done), app.session().mode()) == (1, to)
    assert app.pay() == ([], asked, to)


@_SWITCHES
def test_a_switch_at_the_end_of_a_failed_run_stands(app: _App, to: str, asked: list[str]) -> None:
    def fails() -> object:
        app.while_answering = _nothing
        raise RuntimeError("the model is down")

    app.while_answering = fails
    app.store.meanwhile(lambda: app.session().using_mode(to), _run_is("failed"))
    with pytest.raises(RuntimeError):
        app.send("hello")

    assert (len(app.store.done), app.session().mode()) == (1, to)
    assert app.pay() == ([], asked, to)


@_SWITCHES
@pytest.mark.parametrize("field", ["model", "provider"])
def test_a_switch_while_the_application_sets_a_field_stands(
    app: _App, field: str, to: str, asked: list[str]
) -> None:
    app.store.meanwhile(
        lambda: app.session().using_mode(to), lambda state: state.get(field) == "other"
    )
    getattr(app.session(), f"using_{field}")("other")

    assert getattr(app.session(), field)() == "other"
    assert app.pay() == ([], asked, to)


@pytest.mark.parametrize("moment", ["running", "answering", "completed"])
def test_a_mode_forgotten_during_a_run_is_not_brought_back(app: _App, moment: str) -> None:
    if moment == "answering":

        def forget() -> object:
            app.while_answering = _nothing
            return app.session().forget()

        app.while_answering = forget
    else:
        app.store.meanwhile(lambda: app.session().forget(), _run_is(moment))
    app.send("hello")
    recorded = app.session().run() or {}

    assert (recorded.get("mode"), app.pay()) == (None, ([], ["pay"], "careful"))


@pytest.mark.parametrize(
    ("mode", "ran", "asked"), [("free", ["pay"], []), ("careful", [], ["pay"])]
)
def test_control_without_a_switch(app: _App, mode: str, ran: list[str], asked: list[str]) -> None:
    app.session().using_mode(mode)
    app.send("hello")

    assert (*app.pay(), app.next_mode()) == (ran, asked, mode, mode)


@pytest.mark.parametrize("asks", [False, True], ids=["free", "approved"])
def test_a_tool_that_switches_the_mode_does_not_wait_for_its_own_run(app: _App, asks: bool) -> None:
    app.while_paying = lambda: app.session().using_mode("reader")
    if asks:
        app.session().using_mode("careful")
    questions = app.send("go", calls=True)
    if asks:
        H.record_approval(app.session(), questions[0].id, True)
        app.send("")

    assert (app.ran, app.error, app.next_mode()) == (["pay"], None, "reader")


@pytest.mark.parametrize(
    ("policy", "ran", "asked"),
    [
        ("offer", [], ["pay"]),
        # The mode is read again after the policy: it asks now, and nobody was asked.
        ("call", [], []),
    ],
)
def test_a_policy_that_switches_the_mode_does_not_wait_for_its_own_run(
    app: _App, policy: str, ran: list[str], asked: list[str]
) -> None:
    def switch() -> object:
        setattr(app, policy, _nothing)
        app.session().using_mode("careful")
        return None

    setattr(app, policy, switch)
    questions = app.send("go", calls=True)

    assert (app.ran, [one.tool for one in questions], app.error) == (ran, asked, None)
    assert app.next_mode() == "careful"


def test_a_run_that_cannot_get_the_lock_at_its_start_does_nothing(app: _App) -> None:
    app.store.refuses = True
    app.send("go", calls=True)
    stored = app.session().thread().count()

    assert (app.error, app.used, app.ran, stored) == ("session_locked", [], [], 0)


def test_a_run_that_cannot_get_the_lock_at_its_end_has_stored_its_answer(app: _App) -> None:
    def refuse() -> object:
        app.store.refuses = len(app.used) == 2
        return None

    app.while_answering = refuse
    app.send("go", calls=True)
    error, rows = app.error, [str(row.message) for row in app.session().thread().messages()]
    app.while_answering = _nothing
    app.store.refuses = False

    assert (error, app.ran) == ("session_locked", ["pay"])
    # The message, the step, the start of its call, the result and the answer.
    assert ("pay done" in rows[-2], "done" in rows[-1], len(rows)) == (True, True, 5)
    assert (app.next_mode(), app.error, app.ran) == ("free", None, ["pay"])
