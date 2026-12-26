"""Calls of an application's step end as possibly run when the mode does not gate their tool.

A step the application recorded asks approval for a call whose tool the
CURRENT mode does not gate. The application may have run that call itself, so
whatever ends the call tells the model it may have run, never that it was not
run. Every test enters at the public seam (``record``, ``send``,
``record_approval``) and reads the request the model is sent, or the calls
that ran.
"""

from __future__ import annotations

import json
import tempfile
from typing import Any

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)

MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


def modes(gated: list[str]) -> ModeRegistry:
    return ModeRegistry(
        {
            "default": "chat",
            "modes": {
                "chat": {
                    "system_prompt": "Careful.",
                    "tools": ["pay", "lookup"],
                    "max_steps": 4,
                    "requires_approval": gated,
                }
            },
        }
    )


class Counting:
    def __init__(self, name: str, ran: list[str]) -> None:
        self._name = name
        self._ran = ran

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(self._name)
        return "RAN"


class Model:
    def __init__(self, calls_again: bool = False) -> None:
        self.calls_again = calls_again
        self.requests: list[LlmRequest] = []

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if self.calls_again:
            self.calls_again = False
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall("call_again", "lookup", {"q": "x"}, result_id="call_again")
                ],
            )
        return LlmResponse(text="done", finish_reason="stop")


def a_session() -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-ungated-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    return harness.for_(Participant("User", 1)).session("chat")


def runtime(model: Model, ran: list[str], gated: list[str]) -> AgentRuntime:
    tools = ToolRegistry()
    for name in ("pay", "lookup", "other"):
        tools = tools.register(Counting(name, ran))
    return AgentRuntime(client=model, modes=modes(gated), tools=tools)


def step(tool: str, calls: list[tuple[str, str]]) -> dict[str, Any]:
    """The application's step: it asks approval for each call, with no result."""
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call, "name": tool, "arguments": {"q": "x"}, "result_id": call}
            for call, _ in calls
        ],
        "tool_approval_requests": [
            {"approval_id": approval, "tool_call_id": call} for call, approval in calls
        ],
    }


def later_step() -> list[dict[str, Any]]:
    """A later step of the application's with a call and its result."""
    return [
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_2", "name": "pay", "arguments": {}, "result_id": "call_2"}],
        },
        {
            "type": "tool_result",
            "tool_results": [
                {
                    "tool_call_id": "call_2",
                    "tool_name": "pay",
                    "args": {},
                    "result": "PAID",
                    "tool_call_result_id": "call_2",
                    "artifacts": [],
                }
            ],
            "tool_approval_responses": [],
        },
    ]


def sent(request: LlmRequest, call_id: str) -> list[str]:
    """Every result text the request gives the model for ``call_id``."""
    return [
        str(entry["result"])
        for message in request.messages
        if message.get("type") == "tool_result"
        for entry in message.get("tool_results") or []
        if entry.get("tool_call_id") == call_id
    ]


def test_a_replaced_application_step_call_of_a_tool_the_mode_does_not_gate_reads_as_possibly_run() -> (
    None
):
    session = a_session()
    model = Model()
    ran: list[str] = []
    session.thread().record(
        [{"type": "user", "content": "go"}, step("lookup", [("call_l", "apr_l")]), *later_step()]
    )

    runtime(model, ran, ["pay"]).send(session, "next")

    assert sent(model.requests[0], "call_l") == [MAY_HAVE_RUN]
    assert ran == []


def test_an_application_step_whose_calls_share_an_id_ends_them_as_possibly_run_when_decided() -> (
    None
):
    session = a_session()
    model = Model()
    ran: list[str] = []
    session.thread().record(
        [{"type": "user", "content": "go"}, step("lookup", [("dup", "apr_1"), ("dup", "apr_2")])]
    )
    record_approval(session, "apr_1", True)
    record_approval(session, "apr_2", True)

    runtime(model, ran, ["pay"]).send(session, "next")

    assert sorted(set(sent(model.requests[0], "dup"))) == [MAY_HAVE_RUN]
    assert ran == []


def test_a_call_gated_when_the_application_recorded_it_and_ungated_now_reads_as_possibly_run() -> (
    None
):
    session = a_session()
    model = Model()
    ran: list[str] = []
    session.thread().record(
        [{"type": "user", "content": "go"}, step("lookup", [("call_l", "apr_l")])]
    )

    runtime(model, ran, ["pay"]).send(session, "next")

    assert sent(model.requests[0], "call_l") == [MAY_HAVE_RUN]
    assert ran == []


def test_prints_what_the_model_is_told_when_the_tool_was_ungated_then_and_is_gated_now() -> None:
    session = a_session()
    model = Model()
    ran: list[str] = []
    session.thread().record(
        [{"type": "user", "content": "go"}, step("lookup", [("call_l", "apr_l")])]
    )

    threw = None
    try:
        runtime(model, ran, ["pay", "lookup"]).send(session, "next")
    except Exception as failure:  # noqa: BLE001 - printed, not claimed
        threw = type(failure).__name__

    # A known limit, printed and not claimed: no stored mode says how the step was asked.
    seen = [sent(request, "call_l") for request in model.requests]
    print("KNOWN LIMIT gated now:", json.dumps({"sent": seen, "threw": threw, "ran": ran}))
    assert ran == []


def test_a_call_of_a_tool_the_mode_does_not_offer_never_runs_and_has_one_result() -> None:
    session = a_session()
    model = Model()
    ran: list[str] = []
    session.thread().record(
        [{"type": "user", "content": "go"}, step("other", [("call_l", "apr_l")])]
    )

    runtime(model, ran, ["pay"]).send(session, "next")

    assert len(sent(model.requests[0], "call_l")) == 1
    assert ran == []
