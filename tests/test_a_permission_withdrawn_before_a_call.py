"""Right before a call starts, both policies are asked with the state of that
moment. The tools count their own runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import prism_harness as H

_NOT_AVAILABLE = "Not run: ship is not available to this run."
_NOT_AUTHORIZED = "Not run: this call to ship is not authorized."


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
    """Two calls in one step, "pay" and then "ship", approved by a person or free."""

    def __init__(self, folder: Path, widens: bool, asks: bool = True) -> None:
        self.ran: list[str] = []
        self.while_paying: Callable[[], object] = lambda: None
        self.may_offer: Callable[[H.Session, Any], bool] = lambda _session, _tool: True
        self.may_call: Callable[[H.Session, Any], bool] = lambda _session, _tool: True
        self._replies = [["pay", "ship"]]
        memory, files = H.MemorySessionStore(), H.FileSessionStore(str(folder))
        self._harness = H.PrismHarness(
            drivers={"memory": lambda: memory, "files": lambda: files},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        tools = H.ToolRegistry()
        for name in ("pay", "ship"):
            tools.register(_Tool(name, self))
        mode = {"tools": ["pay", "ship"], "requires_approval": ["*"] if asks else []}
        self._runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry({"default": "build", "modes": {"build": mode, "plan": mode}}),
            tools=tools,
            authorizer=H.ToolAuthorizer(
                enabled=True,
                offer=lambda session, tool: self.may_offer(session, tool),
                call=lambda session, tool, _args: self.may_call(session, tool),
            ),
            allow_legacy_tool_list_widening=widens,
        )
        self.session().using_mode("build")
        if not asks:
            return
        pending = self._runtime.send(self.session(), "go").pending_approvals
        assert [request.tool for request in pending] == ["pay", "ship"]
        for request in pending:
            H.record_approval(self.session(), request.id, True)

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def _client(self, _request: Any) -> H.LlmResponse:
        if not self._replies:
            return H.LlmResponse(text="done", finish_reason="stop")
        calls = [H.LlmToolCall(f"call_{name}", name, {}) for name in self._replies.pop()]
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

    def resume(self, while_waiting: Callable[[], object] = lambda: None) -> None:
        """An empty send. The other worker acts while it waits for the lock."""
        session = self.session()
        take = session.lock

        def lock(callback: Any, *args: Any, **kwargs: Any) -> Any:
            while_waiting()
            return take(callback, *args, **kwargs)

        session.lock = lock  # type: ignore[method-assign]
        self._runtime.send(session, "")

    def go(self) -> None:
        self._runtime.send(self.session(), "go")

    def withdraw(self) -> None:
        self.may_offer = lambda _session, tool: tool.name != "ship"

    def results(self) -> dict[str, str]:
        return {
            entry["tool_name"]: entry["result"]
            for row in self.session().thread().messages()
            for entry in row.message.get("tool_results", [])
        }


def _outside_plan(session: H.Session, tool: Any) -> bool:
    return tool.name != "ship" or session.mode() != "plan"


@pytest.fixture(params=[False, True], ids=["narrowing", "legacy-widening"])
def app(tmp_path: Path, request: pytest.FixtureRequest) -> _App:
    return _App(tmp_path, request.param)


@pytest.mark.parametrize("when", ["while-a-call-runs", "while-waiting"])
def test_a_tool_no_longer_offered_does_not_run(app: _App, when: str) -> None:
    if when == "while-a-call-runs":
        app.while_paying = app.withdraw
        app.resume()
    else:
        app.resume(app.withdraw)

    assert (app.ran, app.results()) == (["pay"], {"pay": "pay done", "ship": _NOT_AVAILABLE})


@pytest.mark.parametrize("policy", ["offer", "call"])
def test_a_policy_reads_the_mode_of_the_moment(app: _App, policy: str) -> None:
    if policy == "offer":
        app.may_offer = _outside_plan
    else:
        app.may_call = _outside_plan
    app.while_paying = lambda: app.session().using_mode("plan")
    app.resume()

    said = _NOT_AVAILABLE if policy == "offer" else _NOT_AUTHORIZED
    assert (app.ran, app.results()) == (["pay"], {"pay": "pay done", "ship": said})


def test_a_policy_that_fails_runs_nothing_and_leaves_the_approval(app: _App) -> None:
    def down(_session: H.Session, tool: Any) -> bool:
        if tool.name == "ship":
            raise OSError("no answer")
        return True

    def lose_the_policy() -> None:
        app.may_offer = down

    app.while_paying = lose_the_policy
    said = None
    try:
        app.resume()
    except OSError as error:
        said = str(error)
    assert (said, app.ran, app.results()) == ("no answer", ["pay"], {"pay": "pay done"})

    app.may_offer = lambda _session, _tool: True
    app.resume()
    assert (app.ran, app.results()["ship"]) == (["pay", "ship"], "ship done")


def test_control_a_permission_that_stays_runs_each_call_once(app: _App) -> None:
    app.resume()
    app.resume()

    assert (app.ran, app.results()) == (["pay", "ship"], {"pay": "pay done", "ship": "ship done"})


@pytest.fixture(params=[False, True], ids=["narrowing", "legacy-widening"])
def free(tmp_path: Path, request: pytest.FixtureRequest) -> _App:
    """The same two calls, and neither needs an approval."""
    return _App(tmp_path, request.param, asks=False)


@pytest.mark.parametrize("why", ["withdrawn", "mode"])
def test_a_call_without_approval_asks_the_offer_policy_again(free: _App, why: str) -> None:
    if why == "withdrawn":
        free.while_paying = free.withdraw
    else:
        free.may_offer = _outside_plan
        free.while_paying = lambda: free.session().using_mode("plan")
    free.go()

    assert (free.ran, free.results()) == (["pay"], {"pay": "pay done", "ship": _NOT_AVAILABLE})


def test_a_call_without_approval_is_judged_with_the_mode_of_the_moment(free: _App) -> None:
    free.may_call = _outside_plan
    free.while_paying = lambda: free.session().using_mode("plan")
    code = None
    try:
        free.go()
    except H.HarnessError as error:
        code = error.code

    assert (code, free.ran) == ("call_not_authorized", ["pay"])
    assert free.results() == {
        "pay": "pay done",
        "ship": "Not run: the call could not be started.",
    }


def test_a_policy_that_fails_before_a_call_without_approval_runs_nothing(free: _App) -> None:
    def down(_session: H.Session, tool: Any) -> bool:
        if tool.name == "ship":
            raise OSError("no answer")
        return True

    def lose_the_policy() -> None:
        free.may_offer = down

    free.while_paying = lose_the_policy
    said = None
    try:
        free.go()
    except OSError as error:
        said = str(error)

    assert (said, free.ran) == ("no answer", ["pay"])
    assert free.results() == {
        "pay": "pay done",
        "ship": "Not run: the call could not be started.",
    }


def test_control_a_free_call_that_stays_allowed_runs_once(free: _App) -> None:
    free.go()

    assert free.ran == ["pay", "ship"]
    assert free.results() == {"pay": "pay done", "ship": "ship done"}
