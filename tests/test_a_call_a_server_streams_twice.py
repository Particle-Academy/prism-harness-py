"""A server sends a whole tool call again in one stream: its last copy runs, once.

The replies come through the installed prism-ai-core. Judged on what a person is asked
and what the tool ran on. No network.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from prism import Prism
from prism.errors import PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import StreamEndEvent, ToolCallEvent
from prism.value_objects.messages import message_from_dict
from test_runtime import GUARDED, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)

A, B = '{"value":"a"}', '{"value":"b"}'


def body(deltas: list[dict[str, Any]], reason: str) -> str:
    choices: list[dict[str, Any]] = [{"index": 0, "delta": delta} for delta in deltas]
    choices.append({"index": 0, "delta": {}, "finish_reason": reason})
    chunks = [json.dumps({"id": "r", "model": "m", "choices": [one]}) for one in choices]
    return "".join(f"data: {chunk}\n\n" for chunk in [*chunks, "[DONE]"])


class Server:
    """Streams two copies of one call, the second with or without its id, then text."""

    def __init__(self, tool: str, second: str, with_id: bool) -> None:
        def copy(arguments: str, call_id: dict[str, str]) -> dict[str, Any]:
            function = {"name": tool, "arguments": arguments}
            return {"tool_calls": [{"index": 0, "function": function, **call_id}]}

        own = {"id": "call_1"}
        copies = [copy(A, own), copy(second, own if with_id else {})]
        self._replies = [body(copies, "tool_calls")]

    def stream(self, _request: HttpRequest) -> HttpStreamResponse:
        text = self._replies.pop(0) if self._replies else body([{"content": "Done."}], "stop")
        return HttpStreamResponse(status=200, headers={}, chunks=iter([text]))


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


def outcome(tool: str, second: str, with_id: bool = True) -> tuple[list[Any], list[Any]]:
    """What a person was asked about and said yes to, or the core's refusal, and what ran."""
    asked: list[Any] = []
    ran: list[Any] = []
    session, server = a_session("guarded"), Server(tool, second, with_id)

    def client(request: LlmRequest) -> LlmResponse:
        config: dict[str, Any] = {
            "api_key": "k",
            "url": "https://llm.example.test/v1",
            "api_format": "chat_completions",
            "stream_transport": server,
        }
        messages = [message_from_dict(message) for message in request.messages]
        pending = Prism.text().using("openai", "m", config).with_messages(messages)
        events = list(pending.as_stream())
        [reason] = [e.finish_reason.value for e in events if isinstance(e, StreamEndEvent)]
        calls = [e.tool_call for e in events if isinstance(e, ToolCallEvent) and e.tool_call]
        return LlmResponse(
            text="",
            finish_reason=reason,
            tool_calls=[LlmToolCall(c.id, c.name, c.decoded_arguments()) for c in calls],
        )

    tools = ToolRegistry().register(Tool("echo", ran)).register(Tool("shout", ran))
    runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)
    try:
        questions = runtime.send(session, "go").pending_approvals
    except PrismError as refused:
        return [refused.code], ran
    for question in questions:
        assert ran == []
        asked.append(question.arguments)
        record_approval(session, question.id, True)
    if asked:
        runtime.send(session, "")
    runtime.send(session, "next")
    return asked, ran


@pytest.mark.parametrize("tool", ["echo", "shout"], ids=["asks", "free"])
@pytest.mark.parametrize(
    ("second", "value"),
    [(A, "a"), (B, "b"), ("", "a")],
    ids=["equal", "other-arguments", "empty"],
)
def test_the_last_copy_runs_once_and_is_what_a_person_sees(
    tool: str, second: str, value: str
) -> None:
    asked = [{"value": value}] if tool == "echo" else []
    assert outcome(tool, second) == (asked, [{"value": value}])


@pytest.mark.parametrize("tool", ["echo", "shout"], ids=["asks", "free"])
def test_a_second_copy_without_its_id_runs_nothing_and_asks_nobody(tool: str) -> None:
    assert outcome(tool, B, with_id=False) == (["malformed_tool_call_arguments"], [])


@pytest.mark.parametrize("tool", ["echo", "shout"], ids=["asks", "free"])
@pytest.mark.parametrize("more", ["null", "[]"])
def test_more_text_that_starts_no_object_runs_nothing_and_asks_nobody(tool: str, more: str) -> None:
    assert outcome(tool, more) == (["malformed_tool_call_arguments"], [])
