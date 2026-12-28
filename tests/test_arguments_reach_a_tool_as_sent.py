"""A tool gets the arguments as the application's client sent them, in a copy made
before the call starts. Without a copy the call does not run, and nothing says it may have.
"""

from __future__ import annotations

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

NOT_COPIED = "Not run: the arguments for pay could not be copied."


class Uncopied(str):
    def __deepcopy__(self, memo: dict[int, Any]) -> str:
        raise RuntimeError("no copy")


def deep(levels: int) -> list[Any]:
    value: list[Any] = []
    for _ in range(levels):
        value = [value]
    return value


def told(sent: dict[Any, Any], gated: bool) -> tuple[list[Any], list[str], list[str], int]:
    """One call with these arguments: what the tool got, which results two later
    requests hold, the keys of the rows stored, and how many questions were asked."""
    session = a_session("chat")
    got: list[Any] = []
    requests: list[LlmRequest] = []

    class Pay:
        name = "pay"

        def handle(self, args: dict[str, Any]) -> str:
            got.append(args)
            return "paid"

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) > 1:
            return LlmResponse(text="done", finish_reason="stop")
        call = LlmToolCall("c1", "pay", sent)
        return LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])

    mode = {
        "system_prompt": "",
        "tools": ["pay"],
        "max_steps": 4,
        "requires_approval": ["pay"] if gated else [],
    }
    modes = ModeRegistry({"default": "chat", "modes": {"chat": mode}})
    runtime = AgentRuntime(client=client, modes=modes, tools=ToolRegistry().register(Pay()))
    asked = runtime.send(session, "go").pending_approvals
    for request in asked:
        record_approval(session, request.id, True)
    runtime.send(session, "")
    runtime.send(session, "next")
    read = [
        entry["result"]
        for request in requests[-2:]
        for row in request.messages
        for entry in row.get("tool_results") or []
    ]
    stored = [key for row in session.thread().messages() for key in row.message]
    return got, read, stored, len(asked)


def test_a_tuple_arrives_as_sent() -> None:
    got, read, _, _ = told({"list": (1.0, {"a": "x"})}, gated=False)
    assert repr(got) == repr([{"list": (1.0, {"a": "x"})}])
    assert read == ["paid", "paid"]


@pytest.mark.parametrize("gated", [False, True], ids=["asks-nobody", "asks"])
def test_a_number_key_in_a_tuple_is_refused_before_it_gets_there(gated: bool) -> None:
    got, read, _, asked = told({"list": (1.0, {1: "x"})}, gated)
    assert (got, asked) == ([], 0)
    assert read == ["Not run: the arguments for pay are not a JSON object."] * 2


@pytest.mark.parametrize("gated", [False, True], ids=["asks-nobody", "asks"])
def test_control_a_number_key_outside_a_tuple_is_refused_before_it_gets_there(gated: bool) -> None:
    got, read, _, asked = told({1: "x"}, gated)
    assert (got, asked) == ([], 0)
    assert read == ["Not run: the arguments for pay are not a JSON object."] * 2


def test_a_value_that_cannot_be_copied_does_not_reach_the_tool() -> None:
    got, read, _, _ = told({"to": Uncopied("ann")}, gated=False)
    assert (got, read) == ([], [NOT_COPIED] * 2)


def test_an_approved_call_too_deep_to_copy_has_no_record_of_a_start() -> None:
    got, read, stored, asked = told({"to": deep(480)}, gated=True)
    assert (len(got), read, asked) == (0, [NOT_COPIED] * 2, 1)
    assert "harness_started" not in stored


@pytest.mark.parametrize("gated", [False, True], ids=["asks-nobody", "approved"])
def test_control_a_call_with_deep_arguments_runs(gated: bool) -> None:
    got, read, _, _ = told({"to": deep(100)}, gated)
    assert (len(got), read) == (1, ["paid"] * 2)
