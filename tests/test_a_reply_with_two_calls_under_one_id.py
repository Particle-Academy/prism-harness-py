"""A model reply that gives two of its calls one id is refused whole.

No result and no answer could say which of the two it is for. None of the
reply's calls runs, nobody is asked, nothing of the reply is stored, and the
conversation goes on with the next message. A call without an id shares none.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
)


def call(call_id: Any, tool: str, value: str) -> LlmToolCall:
    return LlmToolCall(call_id, tool, {"value": value})


class Noting(CountingTool):
    """Notes each run with the value it was called with."""

    def __init__(self, name: str, ran: list[str]) -> None:
        super().__init__(name, {})
        self._ran = ran

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(f"{self.name}:{args.get('value')}")
        return self._ran[-1]


class Chat:
    """A session whose model gives one scripted reply per request, then words.
    ``echo`` needs a person, ``shout`` does not."""

    def __init__(self, *replies: list[LlmToolCall], finish: str = "tool_calls") -> None:
        self.session = a_session("guarded")
        self.ran: list[str] = []
        self.requests: list[LlmRequest] = []
        waiting = list(replies)

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            if waiting:
                return LlmResponse(text="", finish_reason=finish, tool_calls=waiting.pop(0))
            return LlmResponse(text="Done.", finish_reason="stop", structured={})

        tools = ToolRegistry()
        for name in ("echo", "shout"):
            tools.register(Noting(name, self.ran))
        self.runtime = AgentRuntime(client=client, modes=GUARDED, tools=tools)

    def rows(self) -> list[dict[str, Any]]:
        return [entry.message for entry in self.session.thread().messages()]

    def refused(self, turn: Callable[[], object]) -> str:
        with pytest.raises(HarnessError) as caught:
            turn()
        return caught.value.code


REPLIES = {
    "neither-asks": [call("x", "shout", "a"), call("x", "shout", "b")],
    "identical": [call("x", "shout", "a"), call("x", "shout", "a")],
    "identical-and-asking": [call("x", "echo", "a"), call("x", "echo", "a")],
    "both-ask": [call("x", "echo", "a"), call("x", "echo", "b")],
    "the-first-asks": [call("x", "echo", "a"), call("x", "shout", "b")],
    "the-last-asks": [call("x", "shout", "a"), call("x", "echo", "b")],
    "behind-one-of-its-own": [
        call("w", "shout", "a"),
        call("x", "shout", "b"),
        call("y", "echo", "c"),
        call("x", "shout", "d"),
    ],
    "a-number-and-its-text": [call(7, "shout", "a"), call("7", "shout", "b")],
}


@pytest.mark.parametrize("structured", [False, True], ids=["send", "send-structured"])
@pytest.mark.parametrize("reply", REPLIES.values(), ids=REPLIES)
def test_nothing_of_the_reply_runs_asks_or_is_stored(
    reply: list[LlmToolCall], structured: bool
) -> None:
    chat = Chat(reply)

    code = chat.refused(
        lambda: (
            chat.runtime.send_structured(chat.session, "go", {"type": "object"})
            if structured
            else chat.runtime.send(chat.session, "go")
        )
    )

    assert chat.ran == []
    assert code == "duplicate_tool_call_id"
    assert [(row["type"], row.get("content")) for row in chat.rows()] == [("user", "go")]

    after = chat.runtime.send(chat.session, "next")
    assert chat.ran == []
    assert (after.text, after.pending_approvals) == ("Done.", [])
    assert not any(row.get("tool_calls") for row in chat.requests[-1].messages)


def test_the_steps_before_it_stay_as_they_are() -> None:
    chat = Chat([call("a", "shout", "first")], REPLIES["identical"])

    assert chat.refused(lambda: chat.runtime.send(chat.session, "go")) == "duplicate_tool_call_id"
    assert chat.ran == ["shout:first"]

    chat.runtime.send(chat.session, "next")
    assert chat.ran == ["shout:first"]
    [result] = [
        entry for row in chat.requests[-1].messages for entry in row.get("tool_results") or []
    ]
    assert (result["tool_call_id"], result["result"]) == ("a", "shout:first")


def test_calls_without_an_id_share_none() -> None:
    chat = Chat([call("", "shout", "a"), call(None, "shout", "b")])

    chat.runtime.send(chat.session, "go")

    assert chat.ran == ["shout:a", "shout:b"]


def test_two_steps_may_use_the_same_id() -> None:
    chat = Chat([call("x", "shout", "a")], [call("x", "shout", "b")])

    chat.runtime.send(chat.session, "go")

    assert chat.ran == ["shout:a", "shout:b"]


def test_a_reply_that_failed_is_stored_and_runs_nothing() -> None:
    chat = Chat(REPLIES["neither-asks"], finish="error")

    assert chat.refused(lambda: chat.runtime.send(chat.session, "go")) == "model_step_failed"

    assert chat.ran == []
    results = [entry["result"] for row in chat.rows() for entry in row.get("tool_results") or []]
    assert results == ["Not run: model step failed (error)."] * 2
