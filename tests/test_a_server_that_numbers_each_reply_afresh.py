"""A server gives the calls of every reply the same ids. A person's yes counts for one call.

The replies come through the installed prism-ai-core, with its setting
``call_ids_restart_per_reply`` on and off. Every reply holds the same call: the
same id, tool and arguments. Judged on what the tool ran and what a person is
asked. No network.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from prism import Prism, register_provider
from prism.http import HttpRequest, HttpStreamResponse
from prism.providers.openai.provider import OpenAI
from prism.streaming.events import StreamEndEvent, TextDeltaEvent, ToolCallEvent
from prism.value_objects.messages import message_from_dict
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)

PROVIDER = "numbers-each-reply-afresh"


class Server:
    """Answers with the same call ``calls`` times, then with text."""

    def __init__(self, calls: int) -> None:
        self._calls = calls

    def stream(self, _request: HttpRequest) -> HttpStreamResponse:
        self._calls -= 1
        asks = self._calls >= 0
        function = {"name": "echo", "arguments": '{"value":"a"}'}
        call = {"index": 0, "id": "0", "type": "function", "function": function}
        delta = {"tool_calls": [call]} if asks else {"content": "Done."}
        choices = [
            {"index": 0, "delta": delta},
            {"index": 0, "delta": {}, "finish_reason": "tool_calls" if asks else "stop"},
        ]
        chunks = [json.dumps({"id": "r", "model": "m", "choices": [one]}) for one in choices]
        text = "".join(f"data: {chunk}\n\n" for chunk in [*chunks, "[DONE]"])
        return HttpStreamResponse(status=200, headers={}, chunks=iter([text]))


class Chat:
    def __init__(self, restart: bool, calls: int) -> None:
        self.ran: dict[str, int] = {}
        #: The results the model read in the latest request.
        self.read: list[str] = []
        self.session = a_session("guarded")
        self._server = Server(calls)
        register_provider(
            PROVIDER,
            lambda **given: OpenAI(
                api_key="k",
                url="https://llm.example.test/v1",
                api_format="chat_completions",
                call_ids_restart_per_reply=restart,
                **given,
            ),
            replace=True,
        )
        tools = ToolRegistry().register(CountingTool("echo", self.ran))
        tools.register(CountingTool("shout", self.ran))
        self._runtime = AgentRuntime(client=self._client, modes=GUARDED, tools=tools)

    def _client(self, request: LlmRequest) -> LlmResponse:
        rows = [row for message in request.messages for row in message.get("tool_results") or []]
        self.read = [str(row["result"]) for row in rows]
        config: dict[str, Any] = {"stream_transport": self._server}
        messages = [message_from_dict(message) for message in request.messages]
        pending = Prism.text().using(PROVIDER, "m", config).with_messages(messages)
        events = list(pending.as_stream())
        given = [e.tool_call for e in events if isinstance(e, ToolCallEvent) and e.tool_call]
        [reason] = [e.finish_reason.value for e in events if isinstance(e, StreamEndEvent)]
        return LlmResponse(
            text="".join(e.delta for e in events if isinstance(e, TextDeltaEvent)),
            finish_reason=reason,
            tool_calls=[
                LlmToolCall(c.id, c.name, c.decoded_arguments(), result_id=c.result_id)
                for c in given
            ],
        )

    def send(self, prompt: str) -> list[str]:
        """The questions a person is asked after this turn."""
        return [one.id for one in self._runtime.send(self.session, prompt).pending_approvals]

    def approve(self, question: str) -> None:
        record_approval(self.session, question, True)

    def record_the_first_calls_result(self) -> None:
        """The application did the first call itself, and stores its result only now."""
        rows = [entry.message for entry in self.session.thread().messages()]
        call = next(call for row in rows for call in row.get("tool_calls") or [])
        entry = {
            "tool_call_id": call["id"],
            "tool_call_result_id": call["result_id"],
            "tool_name": call["name"],
            "args": call["arguments"],
            "result": "done by the application",
            "artifacts": [],
        }
        row = {"type": "tool_result", "tool_results": [entry], "tool_approval_responses": []}
        self.session.thread().record([row])


SETTINGS = pytest.mark.parametrize("restart", [True, False], ids=["on", "off"])


@SETTINGS
def test_the_approved_call_of_the_first_reply(restart: bool) -> None:
    chat = Chat(restart, calls=1)
    [question] = chat.send("go")
    assert chat.ran == {}
    chat.approve(question)
    assert chat.send("") == []
    assert chat.send("next") == []

    assert chat.ran == {"echo": 1}


@SETTINGS
def test_a_later_call_under_the_same_id_waits_for_a_yes_of_its_own(restart: bool) -> None:
    chat = Chat(restart, calls=2)
    [first] = chat.send("go")
    chat.approve(first)
    [second] = chat.send("")
    assert second != first
    assert chat.ran == {"echo": 1}

    chat.approve(second)
    assert chat.send("") == []
    assert chat.ran == {"echo": 2}


@SETTINGS
def test_the_first_yes_given_again_does_not_run_the_later_call(restart: bool) -> None:
    chat = Chat(restart, calls=2)
    [first] = chat.send("go")
    chat.approve(first)
    [second] = chat.send("")
    assert second != first
    chat.approve(first)
    chat.send("")
    chat.send("next")

    assert chat.ran == {"echo": 1}


@SETTINGS
def test_an_earlier_calls_result_stored_after_the_yes_counts_for_the_later_call(
    restart: bool,
) -> None:
    """A known limit where both calls have one id, and nothing says so. With ids of
    their own the later call runs."""
    chat = Chat(restart, calls=2)
    chat.send("go")
    [second] = chat.send("again")
    chat.approve(second)
    chat.record_the_first_calls_result()
    assert chat.send("") == []
    chat.send("next")

    assert chat.ran == ({"echo": 1} if restart else {})
    assert chat.read[-1] == ("echo:a" if restart else "done by the application")


@SETTINGS
def test_a_first_yes_after_an_earlier_calls_late_result_is_refused_for_the_later_call(
    restart: bool,
) -> None:
    chat = Chat(restart, calls=2)
    chat.send("go")
    [second] = chat.send("again")
    chat.record_the_first_calls_result()
    if restart:
        chat.approve(second)
    else:
        with pytest.raises(HarnessError) as refused:
            chat.approve(second)
        assert refused.value.code == "approval_not_pending"
    assert chat.send("") == []
    chat.send("next")

    assert chat.ran == ({"echo": 1} if restart else {})
    assert chat.read[-1] == ("echo:a" if restart else "done by the application")
