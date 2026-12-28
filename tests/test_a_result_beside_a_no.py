"""A result the application records for a call after a person refused it: the model
reads the no, also when it had not read it yet. Nothing runs.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    RunBudget,
    RunContext,
    ToolRegistry,
    record_approval,
)

DENIED = "User denied tool execution"
REASONS = pytest.mark.parametrize("reason", [None, "Too dear."], ids=["no-reason", "a-reason"])
VALUES = pytest.mark.parametrize("value", [10, 9], ids=["its-arguments", "others"])


class Refused:
    """One conversation in which a person said no to the call ``a``."""

    def __init__(self, reason: str | None) -> None:
        self.ran: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.session = a_session("guarded")
        self.runtime = AgentRuntime(
            client=self._client,
            modes=GUARDED,
            tools=ToolRegistry()
            .register(CountingTool("echo", self.ran))
            .register(CountingTool("shout", self.ran)),
        )
        [asked] = self.runtime.send(self.session, "go").pending_approvals
        record_approval(self.session, asked.id, False, reason)

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if len(self.requests) > 1:
            return LlmResponse(text="done", finish_reason="stop")
        call = LlmToolCall("a", "echo", {"value": 10})
        return LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])

    def stores(self, value: Any) -> None:
        entry: dict[str, Any] = {
            "tool_call_id": "a",
            "tool_name": "echo",
            "args": {"value": value},
            "result": "paid",
            "tool_call_result_id": None,
            "artifacts": [],
        }
        self.session.thread().record(
            [{"type": "tool_result", "tool_results": [entry], "tool_approval_responses": []}]
        )

    def reads(self) -> list[list[str]]:
        """What two further requests hold for the call. No tool runs."""
        sent = len(self.requests)
        for prompt in ("next", "more"):
            self.runtime.send(self.session, prompt)
        assert self.ran == {}
        return [
            [entry["result"] for row in request.messages for entry in row.get("tool_results") or []]
            for request in self.requests[sent:]
        ]


@REASONS
@VALUES
def test_it_is_not_read_before_the_model_has_read_the_no(value: int, reason: str | None) -> None:
    talk = Refused(reason)
    talk.stores(value)
    talk.runtime.send(talk.session, "")
    assert talk.reads() == [[reason or DENIED]] * 2


@REASONS
def test_it_is_not_read_after_a_run_that_stopped_before_the_model(reason: str | None) -> None:
    talk = Refused(reason)
    stopped = RunContext.root("root", RunBudget(4))
    stopped.ledger.cancel()
    talk.runtime.send(talk.session, "", context=stopped)
    assert len(talk.requests) == 1
    talk.stores(10)
    assert talk.reads() == [[reason or DENIED]] * 2


@REASONS
@VALUES
def test_once_the_model_has_read_the_no_it_stays_the_no(value: int, reason: str | None) -> None:
    talk = Refused(reason)
    talk.runtime.send(talk.session, "")
    talk.stores(value)
    assert talk.reads() == [[reason or DENIED]] * 2


@REASONS
def test_control_without_a_result_the_model_reads_the_no(reason: str | None) -> None:
    talk = Refused(reason)
    talk.runtime.send(talk.session, "")
    assert talk.reads() == [[reason or DENIED]] * 2
