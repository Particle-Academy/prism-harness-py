"""A person's yes, given after an update, to a call that was stored before it.

Where a stored step does not show that a waiting call is the serving model's own
call to a tool of the application, its approval expires: the call does not run,
the model reads that it can call again, and the person is asked again. The result
keeps the arguments of its call. Every other waiting call runs on a yes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING

Call = tuple[str, str, dict[str, Any]]
EMPTY: Call = ("", "", {})
A: Call = ("toolu_a", "echo", {"value": 1})
B: Call = ("toolu_b", "echo", {"value": 2})
EXPIRED = "Not run: the approval for echo has expired."
REPEATED = "Tool call was not run because another call in this step has the same id"


def under(call_id: str) -> Call:
    return (call_id, "echo", {"value": 1})


@dataclass
class Talk:
    session: Session
    runtime: AgentRuntime
    ran: dict[str, int]
    requests: list[LlmRequest]
    seen: list[Any]
    asked: list[Call]

    @property
    def runs(self) -> int:
        return self.ran.get("echo", 0)

    def results(self) -> list[tuple[str, dict[str, Any], str]]:
        """The results of the last request for calls that name a tool, in order: the
        call's id, its arguments, its text."""
        return [
            (entry["tool_call_id"], entry["args"], str(entry["result"]))
            for message in self.requests[-1].messages
            for entry in message.get("tool_results") or []
            if entry["tool_name"]
        ]

    def read(self) -> list[str]:
        by_id = {call_id: text for call_id, _, text in self.results()}
        return [by_id.get(call[0], "nothing") for call in self.asked]


def answered(
    calls: list[Call],
    content: dict[str, Any] | None = None,
    approved: bool = True,
    marker: int | None = 1,
) -> Talk:
    """One answer to every waiting call of a step as 0.5.4 stored it, and the next send."""
    session = a_session("guarded")
    ran: dict[str, int] = {}
    requests: list[LlmRequest] = []
    seen: list[Any] = []
    asked = [call for call in calls if call[1] == "echo"]
    marked = {} if marker is None else {"arguments_format": marker}
    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": i, "name": n, "arguments": a} for i, n, a in calls],
                "additional_content": content or {},
                "tool_approval_requests": [
                    {"approval_id": f"apr_{at}", "tool_call_id": call[0], **marked}
                    for at, call in enumerate(asked)
                ],
                "harness_tool_names": ["echo", "shout"],
            },
        ],
        "run-1",
        _HARNESS_RECORDING,
    )

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    events = HarnessEvents()
    events.listen(seen.append)
    tools = ToolRegistry().register(CountingTool("echo", ran)).register(CountingTool("shout", ran))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools, events=events)
    for at in range(len(asked)):
        record_approval(session, f"apr_{at}", approved)
    runtime.send(session, "")
    return Talk(session, runtime, ran, requests, seen, asked)


def blocks(*given: tuple[str, str]) -> dict[str, Any]:
    return {
        "content_blocks": [
            {"type": kind, "id": call_id, "name": "echo", "input": {}} for kind, call_id in given
        ]
    }


@pytest.mark.parametrize(
    ("call", "after", "content"),
    [
        (A, [EMPTY], None),
        (A, [], blocks(("tool_use", "toolu_a"), ("fallback", ""))),
        (A, [], blocks(("fallback", ""))),
        (under("srvtoolu_a"), [], None),
        (under("mcptoolu_a"), [], None),
        (A, [], blocks(("server_tool_use", "toolu_a"))),
        (A, [], blocks(("mcp_tool_use", "toolu_a"))),
    ],
    ids=[
        *("streamed", "stored-block", "no-block"),
        *("server-id", "mcp-id", "server-block", "mcp-block"),
    ],
)
def test_it_does_not_run_and_the_model_can_call_again(
    call: Call, after: list[Call], content: dict[str, Any] | None
) -> None:
    talk = answered([call, *after], content)
    [read] = talk.read()
    assert (talk.runs, read.startswith(EXPIRED)) == (0, True), read


@pytest.mark.parametrize(
    ("calls", "content"),
    [
        ([A, EMPTY, B], None),
        ([A, B], blocks(("tool_use", "toolu_a"), ("fallback", ""), ("tool_use", "toolu_b"))),
    ],
    ids=["streamed", "stored-block"],
)
def test_the_call_after_the_switch_still_runs(
    calls: list[Call], content: dict[str, Any] | None
) -> None:
    talk = answered(calls, content)
    first, second = talk.read()
    assert (talk.runs, first.startswith(EXPIRED), second) == (1, True, "echo:2")


@pytest.mark.parametrize(
    "calls",
    [
        [A],
        [EMPTY, A],
        [under("call_a"), EMPTY],
        [under("9aB3xY7Qz"), EMPTY],
        [("toolu_a", "echo", {"value": None})],
    ],
    ids=["alone", "after", "chat-completions", "mistral", "null"],
)
def test_any_other_approval_stands(calls: list[Call]) -> None:
    talk = answered(calls)
    [read] = talk.read()
    assert (talk.runs, read.startswith("echo:")) == (1, True), read


def test_a_call_with_no_arguments_still_runs() -> None:
    assert answered([("toolu_a", "echo", {})]).runs == 1


def test_a_no_stays_a_no() -> None:
    talk = answered([A, EMPTY], approved=False)
    assert (talk.runs, talk.read()) == (0, ["User denied tool execution"])


WRITTEN: list[tuple[dict[str, Any], int | None, str]] = [
    ({"value": 1}, 1, '{"value":1}'),
    ({"b": [1.0, 1e21, 1e-7], "a": "\u20ac"}, 1, '{"a":"\u20ac","b":[1,1e+21,1e-7]}'),
    ({}, None, "{}"),
]


@pytest.mark.parametrize(("arguments", "marker", "written"), WRITTEN, ids=["one", "more", "none"])
def test_the_result_and_the_event_are_of_the_calls_own_arguments(
    arguments: dict[str, Any], marker: int | None, written: str
) -> None:
    talk = answered([("toolu_a", "echo", arguments), EMPTY], marker=marker)
    given = [(i, args, text.startswith(EXPIRED)) for i, args, text in talk.results()]
    assert given == [("toolu_a", arguments, True)]
    expired = [event for event in talk.seen if event.type == "tool_approval_expired"]
    digest = "sha256:" + hashlib.sha256(written.encode()).hexdigest()
    assert [(event.tool, event.args_digest) for event in expired] == [("echo", digest)]


def test_the_conversation_goes_on_and_a_second_resume_runs_nothing() -> None:
    talk = answered([A, EMPTY])
    talk.runtime.send(talk.session, "")
    talk.runtime.send(talk.session, "next")
    calls = [
        (call["id"], call["arguments"])
        for message in talk.requests[-1].messages
        for call in message.get("tool_calls") or []
        if call["name"]
    ]
    assert calls == [("toolu_a", {"value": 1})]
    assert [(i, given) for i, given, _ in talk.results()] == calls
    assert talk.runs == 0


def test_with_two_calls_under_one_id_none_runs_and_each_keeps_its_arguments() -> None:
    talk = answered([A, EMPTY, ("toolu_a", "echo", {"value": 2})])
    stored = [
        (entry["args"], entry["result"])
        for row in talk.session.thread().messages()
        for entry in row.message.get("tool_results") or []
        if entry["tool_name"]
    ]
    assert stored == [({"value": 1}, REPEATED), ({"value": 2}, REPEATED)]
    assert talk.runs == 0
