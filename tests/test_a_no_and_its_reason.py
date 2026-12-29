"""A refused call reads the person's own reason, and only that call reads it.

Whether the no came before the harness looked at the call or while an earlier
call of the step ran, the model reads the same. Of equal calls of one step the
refused one never runs and the approved one runs once, and neither reads the
other's text. The model is scripted.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session, once

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread import _HARNESS_RECORDING

DENIED = "User denied tool execution"
UNANSWERED = "No approval response provided"
REASONS = pytest.mark.parametrize(
    ("reason", "text"),
    [
        (None, DENIED),
        ("", DENIED),
        ("Too expensive.", "Too expensive."),
        ("Not run: too expensive.", "Not run: too expensive."),
        (UNANSWERED, UNANSWERED),
    ],
    ids=["no-reason", "empty", "a-reason", "begins-like-ours", "one-of-ours"],
)


class Chat:
    """The first reply holds one call per value; every call asks. ``during`` is
    called while a call runs."""

    def __init__(self, *values: str, during: Callable[[Chat], None] | None = None) -> None:
        self.ran: list[str] = []
        self.requests: list[LlmRequest] = []
        self.session = a_session("guarded")
        chat = self

        class Echo(CountingTool):
            def handle(self, args: dict[str, Any]) -> Any:
                chat.ran.append(args.get("value", ""))
                if during is not None and len(chat.ran) == 1:
                    during(chat)
                return f"echo:{args['value']}, run {len(chat.ran)}"

        calls = [LlmToolCall(f"c{n}", "echo", {"value": v}) for n, v in enumerate(values, 1)]
        tools = ToolRegistry().register(Echo("echo", {})).register(CountingTool("shout", {}))
        self.runtime = AgentRuntime(client=once(calls, self.requests), modes=GUARDED, tools=tools)
        self.asked = [p.id for p in self.send("go")] if values else []

    def send(self, prompt: str) -> Any:
        return self.runtime.send(self.session, prompt).pending_approvals

    def decide(self, call: int, approved: bool, reason: str | None = None) -> None:
        record_approval(self.session, self.asked[call - 1], approved, reason)

    def read(self) -> list[str]:
        """The result of each call, in call order, in the request after the next message."""
        self.send("")
        self.send("next")
        messages = self.requests[-1].messages
        calls = [c["id"] for m in messages for c in m.get("tool_calls") or []]
        results = [e for m in messages for e in m.get("tool_results") or []]
        assert sorted(e["tool_call_id"] for e in results) == sorted(calls)
        by_id = {e["tool_call_id"]: e["result"] for e in results}
        return [by_id[one] for one in calls]


@REASONS
def test_a_no_before_the_check(reason: str | None, text: str) -> None:
    chat = Chat("a", "b")
    chat.decide(1, True)
    chat.decide(2, False, reason)

    assert (chat.read(), chat.ran) == (["echo:a, run 1", text], ["a"])


@REASONS
def test_a_no_between_the_check_and_the_start(reason: str | None, text: str) -> None:
    chat = Chat("a", "b", during=lambda chat: chat.decide(2, False, reason))
    chat.decide(1, True)
    chat.decide(2, True)

    assert (chat.read(), chat.ran) == (["echo:a, run 1", text], ["a"])


@REASONS
@pytest.mark.parametrize("refused", [1, 2], ids=["the-first", "the-second"])
def test_one_of_two_equal_calls_is_refused(refused: int, reason: str | None, text: str) -> None:
    chat = Chat("a", "a")
    chat.decide(refused, False, reason)
    chat.decide(3 - refused, True)

    texts = [text, "echo:a, run 1"]
    assert (chat.read(), chat.ran) == (texts if refused == 1 else texts[::-1], ["a"])


@REASONS
def test_a_yes_to_the_second_after_the_conversation_went_on(reason: str | None, text: str) -> None:
    chat = Chat("a", "a")
    chat.decide(1, False, reason)
    assert (chat.read(), chat.ran) == ([text, UNANSWERED], [])

    with suppress(HarnessError):
        chat.decide(2, True)

    assert (chat.read(), chat.ran) == ([text, UNANSWERED], [])


@REASONS
def test_three_equal_calls_with_the_last_yes_while_the_first_runs(
    reason: str | None, text: str
) -> None:
    chat = Chat("a", "a", "a", during=lambda chat: chat.decide(3, True))
    chat.decide(1, True)
    chat.decide(2, False, reason)

    assert (chat.read(), chat.ran) == (["echo:a, run 1", text, "echo:a, run 2"], ["a", "a"])


@REASONS
def test_equal_calls_without_an_id_asked_about_before_the_update(
    reason: str | None, text: str
) -> None:
    """The refusal of the first stays with the first; the second is still open."""
    chat = Chat()
    stored = {
        "id": "",
        "name": "echo",
        "arguments": {"value": "a"},
        "result_id": None,
        "reasoning_id": None,
        "reasoning_summary": None,
    }
    result: dict[str, Any] = {
        "tool_call_id": "",
        "tool_name": "echo",
        "args": {"value": "a"},
        "result": text,
        "tool_call_result_id": None,
        "artifacts": [],
    }
    asked = [{"approval_id": f"apr_{n}", "tool_call_id": ""} for n in (1, 2)]
    no = {"approval_id": "apr_1", "approved": False, "reason": reason}
    chat.session.thread().record(
        [
            {"type": "user", "content": "go", "additional_content": []},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [stored, stored],
                "additional_content": {},
                "tool_approval_requests": asked,
            },
            {"type": "tool_result", "tool_results": [result], "tool_approval_responses": [no]},
        ],
        None,
        _HARNESS_RECORDING,
    )

    assert (chat.read()[0], chat.ran) == (text, [])
