"""A turn that answers an approval takes the session lock itself, so it cannot run inside the
application's own ``session.lock()``. The wait is zero here; the default is 30 seconds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import prism_harness as H


class _Pay:
    name = "pay"

    def __init__(self) -> None:
        self.ran = 0

    def handle(self, _arguments: dict[str, Any]) -> str:
        self.ran += 1
        return "paid"


class _App:
    def __init__(self, folder: Path) -> None:
        self.pay = _Pay()
        self.requests = 0
        self.calls = False
        store = H.FileSessionStore(str(folder))
        self._harness = H.PrismHarness(
            drivers={"files": lambda: store},
            stores={"ephemeral": "files", "durable": "files"},
        )
        mode = {"tools": ["pay"], "requires_approval": ["pay"]}
        self.runtime = H.AgentRuntime(
            client=self._client,
            modes=H.ModeRegistry({"default": "careful", "modes": {"careful": mode}}),
            tools=H.ToolRegistry().register(self.pay),
            config={"lock_wait": 0},
        )

    def session(self) -> H.Session:
        return self._harness.for_(H.Participant("User", 1)).session("support")

    def send_inside_the_lock(self, prompt: str) -> str:
        """The finish reason of the turn, or the code of its error."""
        try:
            return self.session().lock(
                lambda session: str(self.runtime.send(session, prompt).finish_reason)
            )
        except H.HarnessError as error:
            return str(error.code)

    def _client(self, _request: H.LlmRequest) -> H.LlmResponse:
        self.requests += 1
        if not self.calls:
            return H.LlmResponse(text="done", finish_reason="stop")
        self.calls = False
        call = H.LlmToolCall("call_1", "pay", {})
        return H.LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])


@pytest.fixture
def app(tmp_path: Path) -> _App:
    return _App(tmp_path)


@pytest.mark.parametrize("prompt", ["", "and then?"], ids=["empty", "new-message"])
def test_an_approved_call_does_not_run_inside_the_session_lock(app: _App, prompt: str) -> None:
    app.calls = True
    [question] = app.runtime.send(app.session(), "go").pending_approvals
    H.record_approval(app.session(), question.id, True)
    said = app.send_inside_the_lock(prompt)

    assert (said, app.pay.ran, app.requests) == ("session_locked", 0, 1)

    # The approval is still stored: outside the lock the call runs, once.
    app.runtime.send(app.session(), "")
    app.runtime.send(app.session(), "")
    assert app.pay.ran == 1


def test_control_a_turn_with_nothing_to_answer_runs_inside_the_lock(app: _App) -> None:
    assert (app.send_inside_the_lock("hello"), app.requests) == ("stop", 1)
