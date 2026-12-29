"""Some servers finish a reply that holds tool calls with ``stop``. Its calls run like any others.

The replies come through the installed prism-ai-core, streamed and whole. Judged on what a
person is asked, what the tool ran on, and what the next request holds. No network.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from prism import Prism
from prism.errors import PrismError
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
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

WHOLE, CUT = '{"value":"a"}', '{"value":'
END = 2 * chr(10)


class Server:
    """Gives one reply with one call that finishes with ``stop``, then text."""

    def __init__(self, tool: str, arguments: str) -> None:
        function = {"name": tool, "arguments": arguments}
        call = {"index": 0, "id": "call_1", "type": "function", "function": function}
        self._parts: list[dict[str, Any]] = [{"tool_calls": [call]}, {"content": "Done."}]
        self.requests: list[Any] = []

    def _reply(self, request: HttpRequest, key: str) -> str:
        self.requests.append(json.loads(request.body or b"null"))
        part = {"role": "assistant", "content": "", **self._parts.pop(0)}
        choice = {"index": 0, key: part, "finish_reason": "stop"}
        return json.dumps({"id": "r", "model": "m", "choices": [choice]})

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=self._reply(request, "message").encode())

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        chunks = [f"data: {self._reply(request, 'delta')}{END}", f"data: [DONE]{END}"]
        return HttpStreamResponse(status=200, headers={}, chunks=iter(chunks))


class Tool:
    def __init__(self, name: str, ran: list[Any]) -> None:
        self.name = name
        self._ran = ran

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(args)
        return "the result"


def arguments_of(call: Any) -> Any:
    """The arguments, or the text of the ones that cannot be read."""
    try:
        return call.decoded_arguments()
    except PrismError:
        return call.arguments


class App:
    def __init__(self, tool: str, arguments: str, streams: bool) -> None:
        self.server = Server(tool, arguments)
        self.session = a_session("guarded")
        self.ran: list[Any] = []
        self._streams = streams
        tools = ToolRegistry()
        for name in ("echo", "shout"):
            tools.register(Tool(name, self.ran))
        self.runtime = AgentRuntime(client=self._client, modes=GUARDED, tools=tools)

    def _client(self, request: LlmRequest) -> LlmResponse:
        config: dict[str, Any] = {
            "api_key": "k",
            "url": "https://llm.example.test/v1",
            "api_format": "chat_completions",
            "transport": self.server,
            "stream_transport": self.server,
        }
        messages = [message_from_dict(message) for message in request.messages]
        pending = Prism.text().using("openai", "m", config).with_messages(messages)
        if self._streams:
            events = list(pending.as_stream())
            calls = [e.tool_call for e in events if isinstance(e, ToolCallEvent) and e.tool_call]
            [reason] = [e.finish_reason.value for e in events if isinstance(e, StreamEndEvent)]
        else:
            response = pending.as_text()
            calls, reason = list(response.tool_calls), response.finish_reason.value
        assert reason == "stop"
        made = [LlmToolCall(call.id, call.name, arguments_of(call)) for call in calls]
        return LlmResponse(text="" if made else "Done.", finish_reason=reason, tool_calls=made)

    def stored(self) -> list[str]:
        rows = [entry.message for entry in self.session.thread().messages()]
        return [entry["result"] for row in rows for entry in row.get("tool_results") or []]

    def read(self) -> list[tuple[str, str]]:
        """What the model reads as results in the last request."""
        sent = self.server.requests[-1]["messages"]
        return [(m["tool_call_id"], m["content"]) for m in sent if m["role"] == "tool"]


@pytest.fixture(params=[True, False], ids=["streamed", "whole"])
def streams(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


def test_a_free_call_runs_once_and_its_result_is_sent(streams: bool) -> None:
    app = App("shout", WHOLE, streams)
    ended = app.runtime.send(app.session, "go")

    assert app.ran == [{"value": "a"}]
    assert app.stored() == ["the result"]
    assert app.read() == [("call_1", "the result")]
    assert (ended.finish_reason, ended.text, len(app.server.requests)) == ("stop", "Done.", 2)


def test_a_call_that_needs_approval_runs_once_after_the_yes(streams: bool) -> None:
    app = App("echo", WHOLE, streams)
    waiting = app.runtime.send(app.session, "go")

    assert (app.ran, app.stored(), len(app.server.requests)) == ([], [], 1)
    assert waiting.finish_reason == "awaiting_approval"
    [question] = waiting.pending_approvals
    assert (question.tool, question.arguments) == ("echo", {"value": "a"})

    record_approval(app.session, question.id, True)
    ended = app.runtime.send(app.session, "")
    assert app.ran == [{"value": "a"}]
    assert app.read() == [("call_1", "the result")]
    assert ended.finish_reason == "stop"


@pytest.mark.parametrize("tool", ["shout", "echo"], ids=["free", "asks"])
def test_a_call_that_was_cut_does_not_run_and_the_model_reads_why(tool: str, streams: bool) -> None:
    app = App(tool, CUT, streams)
    ended = app.runtime.send(app.session, "go")

    why = f"Not run: the arguments for {tool} are not a JSON object."
    assert (app.ran, app.stored(), app.read()) == ([], [why], [("call_1", why)])
    assert ended.finish_reason == "stop"
    assert list(ended.pending_approvals) == []
