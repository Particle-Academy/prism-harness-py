"""A tool call in the first event of an Anthropic stream runs only as its own block sent it.

A call that stands only there ends the run with an error: nothing runs and nobody is
asked. The replies come through the installed prism-ai-core. No network.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from prism import Prism
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import StreamEndEvent, TextDeltaEvent, ToolCallEvent
from prism.value_objects.messages import message_from_dict
from test_runtime import GUARDED, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
)

Blocks = list[dict[str, Any]]


def a_call(tool: str, value: str = "a", call_id: str = "toolu_1") -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": tool, "input": {"value": value}}


class Server:
    """Answers with ``there`` in the first event and ``sent`` in blocks, then with text."""

    def __init__(self, there: Blocks, sent: Blocks, stop_reason: str) -> None:
        self._replies = [(there, sent, stop_reason), ([], [], "end_turn")]

    def stream(self, _request: HttpRequest) -> HttpStreamResponse:
        there, sent, stop_reason = self._replies.pop(0)
        usage = {"input_tokens": 1, "output_tokens": 1}
        events: list[dict[str, Any]] = [
            {"type": "message_start", "message": {"id": "m", "content": there, "usage": usage}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hi."},
            },
            {"type": "content_block_stop", "index": 0},
        ]
        for index, block in enumerate(sent, 1):
            piece = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            opened = {**block, "input": {}}
            events += [
                {"type": "content_block_start", "index": index, "content_block": opened},
                {"type": "content_block_delta", "index": index, "delta": piece},
                {"type": "content_block_stop", "index": index},
            ]
        events += [
            {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": usage},
            {"type": "message_stop"},
        ]
        chunks = [f"data: {json.dumps(event)}\n\n" for event in events]
        return HttpStreamResponse(status=200, headers={}, chunks=iter(chunks))


class Tool:
    def __init__(self, name: str, ran: list[Any]) -> None:
        self._name = name
        self._ran = ran

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(args)
        return "done"


def outcome(
    there: Blocks, sent: Blocks, stop_reason: str = "tool_use"
) -> tuple[str | None, int, list[Any]]:
    """The code of the error that ended the run, how many questions, and what ran."""
    ran: list[Any] = []
    server = Server(there, sent, stop_reason)

    def client(request: LlmRequest) -> LlmResponse:
        messages = [message_from_dict(message) for message in request.messages]
        config = {"api_key": "k", "stream_transport": server}
        pending = Prism.text().using("anthropic", "m", config).with_messages(messages)
        events = list(pending.as_stream())
        [reason] = [e.finish_reason.value for e in events if isinstance(e, StreamEndEvent)]
        calls = [e.tool_call for e in events if isinstance(e, ToolCallEvent) and e.tool_call]
        return LlmResponse(
            text="".join(e.delta for e in events if isinstance(e, TextDeltaEvent)),
            finish_reason=reason,
            tool_calls=[LlmToolCall(c.id, c.name, c.decoded_arguments()) for c in calls],
        )

    tools = ToolRegistry().register(Tool("echo", ran)).register(Tool("shout", ran))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    session = a_session("guarded")
    failed = None
    try:
        runtime.send(session, "go")
    except HarnessError as error:
        failed = str(error.code)
    rows = [entry.message for entry in session.thread().messages()]
    return failed, sum(len(row.get("tool_approval_requests") or []) for row in rows), ran


TOOLS = pytest.mark.parametrize("tool", ["echo", "shout"], ids=["asks", "free"])


@TOOLS
@pytest.mark.parametrize("stop_reason", ["tool_use", "end_turn"])
def test_a_call_only_there_ends_the_run_with_an_error(tool: str, stop_reason: str) -> None:
    assert outcome([a_call(tool)], [], stop_reason) == ("model_step_failed", 0, [])


@TOOLS
def test_so_does_one_of_two_that_does_not_arrive(tool: str) -> None:
    there = [a_call(tool), a_call(tool, "b", "toolu_2")]
    assert outcome(there, [a_call(tool)]) == ("model_step_failed", 0, [])


@pytest.mark.parametrize("value", ["a", "b"], ids=["same", "other"])
def test_a_call_that_arrives_runs_once_as_its_block_sent_it(value: str) -> None:
    assert outcome([a_call("shout", value)], [a_call("shout")]) == (None, 0, [{"value": "a"}])


def test_a_call_that_arrives_and_needs_a_yes_is_asked_about_once() -> None:
    assert outcome([a_call("echo")], [a_call("echo")]) == (None, 1, [])


@pytest.mark.parametrize(
    "there", [[], [{"type": "text", "text": "there"}]], ids=["nothing", "text"]
)
def test_the_run_answers_without_a_call_there(there: Blocks) -> None:
    assert outcome(there, [], "end_turn") == (None, 0, [])
