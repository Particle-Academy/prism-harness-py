"""A provider can switch models inside one reply. Only the serving model's calls run.

Anthropic marks the switch with a ``fallback`` block. A call whose ``tool_use``
block stands before the last one was made by the model that declined the turn: it
is never run, asked about, stored or sent. Where the reply does not say which
model made a call, the whole reply is refused before anything of it is stored or
run, and the conversation goes on with the next message.

The rows named after the core send a body through the installed prism-ai-core,
and expect what that version of the core supports. No network.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from prism import Prism, PrismError
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.providers.anthropic import replay
from prism.providers.anthropic.maps import map_messages as anthropic_map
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
from prism_harness.thread import _HARNESS_RECORDING

#: Whether the installed core itself leaves out the calls of a model that declined.
KNOWS_THE_SWITCH = hasattr(replay, "has_fallback")
REFUSED = "unreplayable_stored_content"
SWITCH = {"type": "fallback"}
HI = {"type": "text", "text": "Hi."}


def use(call_id: str, value: str, name: str = "shout") -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": {"value": value}}


def call(call_id: str, value: str, name: str = "shout") -> LlmToolCall:
    return LlmToolCall(call_id, name, {"value": value})


def reply(
    content: list[dict[str, Any]], *calls: LlmToolCall, stop: str = "tool_use", finish: str = ""
) -> LlmResponse:
    return LlmResponse(
        text="Hi.",
        finish_reason=finish or {"tool_use": "tool_calls", "end_turn": "stop"}.get(stop, "length"),
        tool_calls=list(calls),
        additional_content={"content_blocks": content, "stop_reason": stop},
    )


class Noting(CountingTool):
    def __init__(self, name: str, ran: list[str]) -> None:
        super().__init__(name, {})
        self._ran = ran

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(f"{self.name}:{args.get('value')}")
        return self._ran[-1]


class Chat:
    """``echo`` asks a person, ``shout`` does not."""

    def __init__(self, *replies: LlmResponse) -> None:
        self.ran: list[str] = []
        self.requests: list[LlmRequest] = []
        self.session = a_session("guarded")
        self._replies = list(replies)
        tools = ToolRegistry().register(Noting("echo", self.ran))
        self.runtime = AgentRuntime(
            client=self._client,
            modes=GUARDED,
            tools=tools.register(Noting("shout", self.ran)),
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(deepcopy(request))
        if self._replies:
            return self._replies.pop(0)
        return LlmResponse(text="Done.", finish_reason="stop")

    def types(self) -> list[str]:
        return [entry.message["type"] for entry in self.session.thread().messages()]

    def sent(self) -> list[tuple[str, str, str]]:
        """The calls of the last request, each with its one result."""
        messages = self.requests[-1].messages
        calls = [c for m in messages for c in m.get("tool_calls") or []]
        entries = [e for m in messages for e in m.get("tool_results") or []]
        results = {entry["tool_call_id"]: entry["result"] for entry in entries}
        assert len({c["id"] for c in calls}) == len(calls) == len(entries) == len(results)
        if KNOWS_THE_SWITCH:
            # Asked only of a core that keeps the switch in the stored content.
            blocks = [
                block
                for message in anthropic_map([message_from_dict(m) for m in deepcopy(messages)])
                if isinstance(message["content"], list)
                for block in message["content"]
            ]
            assert [b["id"] for b in blocks if b["type"] == "tool_use"] == [c["id"] for c in calls]
            assert {
                b["tool_use_id"]: b["content"] for b in blocks if b["type"] == "tool_result"
            } == results
        return [(c["name"], c["arguments"]["value"], results[c["id"]]) for c in calls]

    def refuses(self) -> None:
        """The reply is refused, nothing of it ran or was stored, and the chat goes on."""
        with pytest.raises(HarnessError) as refused:
            self.runtime.send(self.session, "go")
        assert refused.value.code == REFUSED
        assert (self.ran, self.types()) == ([], ["user"])
        assert self.runtime.send(self.session, "next").text == "Done."
        assert (self.ran, self.sent()) == ([], [])


class Answers:
    """A provider that answers one request with this body, whole or streamed."""

    def __init__(self, content: list[dict[str, Any]], stop: str) -> None:
        self._content, self._stop = content, stop

    def send(self, request: HttpRequest) -> HttpResponse:
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": self._content,
            "stop_reason": self._stop,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return HttpResponse(status=200, body=json.dumps(body).encode())

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        start = {"id": "msg_1", "model": "claude-sonnet-5-5", "usage": {"input_tokens": 1}}
        sent: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
        for index, block in enumerate(self._content):
            opening, deltas = dict(block), []
            if block["type"] == "tool_use":
                opening["input"] = {}
                piece = json.dumps(block["input"])
                deltas = [{"type": "input_json_delta", "partial_json": piece}]
            if block["type"] == "text":
                opening["text"] = ""
                deltas = [{"type": "text_delta", "text": block["text"]}]
            sent.append({"type": "content_block_start", "index": index, "content_block": opening})
            sent += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
            sent.append({"type": "content_block_stop", "index": index})
        delta = {"stop_reason": self._stop}
        sent.append({"type": "message_delta", "delta": delta, "usage": {"output_tokens": 1}})
        sent.append({"type": "message_stop"})
        text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in sent)
        return HttpStreamResponse(status=200, headers={}, chunks=iter([text]))


def from_the_core(content: list[dict[str, Any]], stop: str, streamed: bool) -> LlmResponse:
    """The reply a client built on the installed core hands to the harness."""
    provider = Answers(content, stop)
    config = {"api_key": "sk-test", "transport": provider, "stream_transport": provider}
    pending = Prism.text().using("anthropic", "claude-sonnet-5-5", config).with_prompt("go")
    if not streamed:
        whole = pending.as_text()
        given, text, reason = whole.tool_calls, whole.text, whole.finish_reason.value
        extra = dict(whole.additional_content)
    else:
        events = list(pending.as_stream())
        given = [e.tool_call for e in events if isinstance(e, ToolCallEvent) and e.tool_call]
        text = "".join(event.delta for event in events if isinstance(event, TextDeltaEvent))
        [reason] = [e.finish_reason.value for e in events if isinstance(e, StreamEndEvent)]
        extra = {}
    calls = [LlmToolCall(c.id, c.name, c.decoded_arguments(), result_id=c.result_id) for c in given]
    return LlmResponse(text=text, finish_reason=reason, tool_calls=calls, additional_content=extra)


WAYS = pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])


@pytest.mark.parametrize("between", [[], [SWITCH]], ids=["one-model", "two-models"])
def test_the_core_hands_over_no_whole_reply_that_waits_for_tools(
    between: list[dict[str, Any]],
) -> None:
    """Only a stream hands such calls to a client; ``as_text`` raises."""
    content = [HI, use("toolu_1", "a"), *between, use("toolu_2", "b")]
    with pytest.raises(PrismError) as refused:
        from_the_core(content, "tool_use", streamed=False)
    assert refused.value.code == "tool_loop_not_supported"


def test_only_the_serving_models_call_of_a_streamed_reply_from_the_core_runs() -> None:
    content = [HI, use("toolu_1", "a"), SWITCH, use("toolu_2", "b")]
    chat = Chat(from_the_core(content, "tool_use", streamed=True))
    if not KNOWS_THE_SWITCH:
        chat.refuses()
        return

    assert chat.runtime.send(chat.session, "go").text == "Done."
    assert chat.ran == ["shout:b"]
    assert chat.sent() == [("shout", "b", "shout:b")]


@WAYS
def test_an_answer_after_a_declined_call_from_the_core_is_read(streamed: bool) -> None:
    chat = Chat(from_the_core([use("toolu_1", "a"), SWITCH, HI], "end_turn", streamed))
    if streamed and not KNOWS_THE_SWITCH:
        chat.refuses()
        return

    assert chat.runtime.send(chat.session, "go").text == "Hi."
    assert (chat.ran, chat.types()) == ([], ["user", "assistant"])
    assert chat.runtime.send(chat.session, "next").text == "Done."
    assert chat.sent() == []


def test_the_core_hands_over_a_reply_that_did_not_switch() -> None:
    content = [HI, use("toolu_1", "a"), use("toolu_2", "b")]
    chat = Chat(from_the_core(content, "tool_use", streamed=True))

    assert chat.runtime.send(chat.session, "go").text == "Done."
    assert chat.ran == ["shout:a", "shout:b"]
    assert chat.sent() == [("shout", "a", "shout:a"), ("shout", "b", "shout:b")]


@pytest.mark.parametrize("second", ["toolu_1", "toolu_2"], ids=["one-id", "two-ids"])
@pytest.mark.parametrize("value", ["a", "b"], ids=["equal-arguments", "other-arguments"])
def test_only_the_call_after_the_switch_runs(value: str, second: str) -> None:
    content = [use("toolu_1", "a"), SWITCH, HI, use(second, value)]
    chat = Chat(reply(content, call("toolu_1", "a"), call(second, value)))

    assert chat.runtime.send(chat.session, "go").text == "Done."
    assert chat.ran == [f"shout:{value}"]
    assert chat.sent() == [("shout", value, f"shout:{value}")]
    stored = next(
        m.message for m in chat.session.thread().messages() if m.message["type"] == "assistant"
    )
    assert [c["id"] for c in stored["tool_calls"]] == [second]
    assert stored["additional_content"]["content_blocks"] == [SWITCH, HI, use(second, value)]


@pytest.mark.parametrize("approved", [True, False], ids=["yes", "no"])
def test_nobody_is_asked_about_a_declined_call(approved: bool) -> None:
    content = [use("toolu_1", "a", "echo"), SWITCH, use("toolu_2", "b", "echo")]
    chat = Chat(reply(content, call("toolu_1", "a", "echo"), call("toolu_2", "b", "echo")))

    [pending] = chat.runtime.send(chat.session, "go").pending_approvals
    assert (pending.tool_call_id, pending.arguments) == ("toolu_2", {"value": "b"})
    record_approval(chat.session, pending.id, approved, None if approved else "Not today.")
    chat.runtime.send(chat.session, "")
    chat.runtime.send(chat.session, "next")

    assert chat.ran == (["echo:b"] if approved else [])
    assert chat.sent() == [("echo", "b", "echo:b" if approved else "Not today.")]


@pytest.mark.parametrize(
    "given",
    [
        reply([SWITCH, HI], call("toolu_1", "a")),
        reply([SWITCH, HI], call("toolu_1", "a"), stop="max_tokens"),
        reply([SWITCH, HI], call("toolu_1", "a"), stop="pause_turn", finish="stop"),
        reply(
            [SWITCH, HI, use("toolu_2", "b")],
            call("toolu_1", "a"),
            call("toolu_2", "b"),
            stop="end_turn",
        ),
        reply([SWITCH, use("toolu_1", "a", "echo")], call("toolu_1", "a", "shout")),
    ],
    ids=["calls-tools", "cut-off", "paused", "another-call-has-its-block", "another-tool"],
)
def test_a_reply_that_does_not_say_whose_a_call_is_is_refused(given: LlmResponse) -> None:
    Chat(given).refuses()


def test_an_empty_call_after_another_call_is_refused() -> None:
    empty = LlmToolCall("", "", {})
    Chat(LlmResponse("", "tool_calls", [call("a", "a"), empty, call("b", "b")])).refuses()
    Chat(LlmResponse("", "tool_calls", [empty, call("a", "a"), empty])).refuses()


def test_a_chat_that_holds_such_a_reply_goes_on() -> None:
    chat = Chat()
    stored = {
        "id": "toolu_1",
        "name": "shout",
        "arguments": {"value": "a"},
        "result_id": None,
        "reasoning_id": None,
        "reasoning_summary": None,
    }
    result: dict[str, Any] = {
        "tool_call_id": "toolu_1",
        "tool_name": "shout",
        "args": {"value": "a"},
        "result": "shout:a",
        "tool_call_result_id": None,
        "artifacts": [],
    }
    chat.session.thread().record(
        [
            {
                "type": "assistant",
                "content": "Hi.",
                "tool_calls": [stored],
                "additional_content": {"content_blocks": [SWITCH, HI]},
                "tool_approval_requests": [],
            },
            {"type": "tool_result", "tool_results": [result], "tool_approval_responses": []},
        ],
        None,
        _HARNESS_RECORDING,
    )

    assert chat.runtime.send(chat.session, "next").text == "Done."
    assert (chat.ran, chat.sent()) == ([], [("shout", "a", "shout:a")])
