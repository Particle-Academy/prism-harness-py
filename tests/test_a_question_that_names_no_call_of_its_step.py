"""A stored question can name an id that no call of its step has.

A yes to it is refused and not recorded, and runs nothing. In a step the application
recorded, the application may have run the call, and the model reads that. In a step the
harness recorded, the model reads that nobody answered for the call.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING


@pytest.mark.parametrize(
    ("by_application", "expected"),
    [
        (True, "Tool call has no stored result, it may have run"),
        (False, "No approval response provided"),
    ],
    ids=["recorded-by-the-application", "recorded-by-the-harness"],
)
def test_a_yes_to_it_is_refused_and_runs_nothing(by_application: bool, expected: str) -> None:
    session = a_session("guarded")
    ran: dict[str, int] = {}
    requests: list[LlmRequest] = []
    step: dict[str, Any] = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_1", "name": "echo", "arguments": {"value": 1}}],
        "tool_approval_requests": [
            {"approval_id": "apr_0", "tool_call_id": "call_other", "arguments_format": 1}
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    origin = None if by_application else _HARNESS_RECORDING
    session.thread().record([{"type": "user", "content": "go"}, step], "run-1", origin)

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    stored = session.thread().count()
    said = None
    try:
        record_approval(session, "apr_0", True)
    except HarnessError as error:
        said = error.code
    assert (said, session.thread().count()) == ("approval_not_pending", stored)
    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    AgentRuntime(client=client, modes=GUARDED, tools=tools).send(session, "")

    read = [
        entry["result"]
        for message in requests[0].messages
        for entry in message.get("tool_results") or []
    ]
    assert (ran, read) == ({}, [expected])


def a_question_in_its_own_row(calls: list[dict[str, Any]]) -> Session:
    """As 0.1.0 stored it: a row after the turn, under the id of the call."""
    session = a_session("guarded")
    turn = {"type": "assistant", "content": "Shall I?", "tool_calls": calls}
    asked = {"id": "c1", "tool": "echo", "arguments": {"value": "x"}}
    question = {"type": "tool_approval_request", "approvals": [asked]}
    session.thread().record([{"type": "user", "content": "go"}, turn, question])
    return session


def test_control_a_yes_to_a_question_in_its_own_row_runs_the_call_once() -> None:
    session = a_question_in_its_own_row([{"id": "c1", "name": "echo", "arguments": {"value": "x"}}])
    ran: dict[str, int] = {}
    record_approval(session, "c1", True)
    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    runtime = AgentRuntime(
        client=lambda _: LlmResponse(text="Done.", finish_reason="stop"), modes=GUARDED, tools=tools
    )
    runtime.send(session, "")
    runtime.send(session, "next")

    assert ran == {"echo": 1}


@pytest.mark.parametrize(
    "calls",
    [[], [{"id": "c2", "name": "echo", "arguments": {"value": "x"}}]],
    ids=["a-turn-without-a-call", "a-turn-with-another-call"],
)
def test_a_yes_to_a_question_in_its_own_row_about_no_call_is_refused(
    calls: list[dict[str, Any]],
) -> None:
    session = a_question_in_its_own_row(calls)
    stored = session.thread().count()
    said = None
    try:
        record_approval(session, "c1", True)
    except HarnessError as error:
        said = error.code

    assert (said, session.thread().count()) == ("approval_not_pending", stored)
