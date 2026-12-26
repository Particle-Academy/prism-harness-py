"""A tool gets a copy of its arguments: what it changes in them is stored nowhere."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_runtime import a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    ToolRegistry,
    record_approval,
)

SENT = {"to": ["ann"], "sum": {"value": 5, "in": "USD"}, "note": "x"}
CHANGES: dict[str, Callable[[dict[str, Any]], Any]] = {
    "a-list": lambda args: args["to"].append("bob"),
    "an-object": lambda args: args["sum"].update(value=900),
    "a-key": lambda args: args.update(note="y"),
    "control-nothing": lambda args: None,
}


def a_mode(gated: bool) -> ModeRegistry:
    mode = {"system_prompt": "", "tools": ["pay"], "max_steps": 4}
    asks = {"requires_approval": ["pay"]} if gated else {}
    return ModeRegistry({"default": "chat", "modes": {"chat": {**mode, **asks}}})


@pytest.mark.parametrize("gated", [False, True], ids=["asks-nobody", "approved"])
@pytest.mark.parametrize("change", list(CHANGES))
def test_the_model_reads_its_result_beside_the_arguments_it_sent(change: str, gated: bool) -> None:
    session = a_session("chat")
    ran: list[dict[str, Any]] = []
    requests: list[LlmRequest] = []

    class Pay:
        name = "pay"

        def handle(self, args: dict[str, Any]) -> str:
            CHANGES[change](args)
            ran.append(args)
            return "paid"

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) > 1:
            return LlmResponse(text="done", finish_reason="stop")
        call = LlmToolCall("c1", "pay", {**SENT, "to": ["ann"], "sum": {"value": 5, "in": "USD"}})
        return LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])

    runtime = AgentRuntime(client=client, modes=a_mode(gated), tools=ToolRegistry().register(Pay()))
    for request in runtime.send(session, "go").pending_approvals:
        record_approval(session, request.id, True)
    if gated:
        runtime.send(session, "")

    expected = {**SENT, "to": ["ann"], "sum": {"value": 5, "in": "USD"}}
    CHANGES[change](expected)
    assert ran == [expected]
    [result] = [entry for row in requests[-1].messages for entry in row.get("tool_results") or []]
    assert (result["args"], result["result"]) == (SENT, "paid")
