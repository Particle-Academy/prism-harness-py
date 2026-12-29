"""An application stores a call once more, with a new question.

The first one is done or still waits. The id, the tool and the arguments are the same, so it is no new call. A yes to the new
question is refused, one the application stored itself starts nothing, and the call is sent
once. Another tool or other arguments under the id make another call, which waits for its
own yes. The model is scripted, and the tools count their own runs.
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
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.resume_rows import pending_approval_ids

PARIS = {"id": "weather", "name": "echo", "arguments": {"city": "Paris"}}
ROME = {"id": "weather", "name": "echo", "arguments": {"city": "Rome"}}


def a_step(calls: list[dict[str, Any]], *approvals: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [dict(call) for call in calls],
        "tool_approval_requests": [
            {"approval_id": approval, "tool_call_id": "weather"} for approval in approvals
        ],
    }


def a_stored_yes(approval: str) -> dict[str, Any]:
    given = {"approval_id": approval, "approved": True, "reason": None}
    return {"type": "tool_result", "tool_results": [], "tool_approval_responses": [given]}


class _Echo(CountingTool):
    """Does something in the application while it runs, once."""

    def __init__(self, counts: dict[str, int]) -> None:
        super().__init__("echo", counts)
        self.meanwhile: Callable[[], object] = lambda: None

    def handle(self, args: dict[str, Any]) -> Any:
        meanwhile, self.meanwhile = self.meanwhile, lambda: None
        meanwhile()
        return super().handle(args)


class _Chat:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.echo = _Echo(self.counts)
        self.runtime = AgentRuntime(
            client=self._client,
            modes=GUARDED,
            tools=ToolRegistry().register(self.echo).register(CountingTool("shout", self.counts)),
        )
        self.session: Session = a_session("guarded", self.runtime)

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return LlmResponse(text="Sunny.", finish_reason="stop")

    def record(self, *rows: dict[str, Any]) -> None:
        self.session.thread().record(list(rows))

    def paris_waits(self) -> None:
        self.record({"type": "user", "content": "Weather in Paris?"}, a_step([PARIS], "apr_1"))

    def paris_ran(self) -> None:
        self.paris_waits()
        record_approval(self.session, "apr_1", True)
        self.runtime.send(self.session, "")
        assert self.counts == {"echo": 1}

    def pending(self) -> list[str]:
        return pending_approval_ids(self.session.thread().rows())

    def refuses(self, approval: str) -> None:
        before = self.session.thread().count()
        with pytest.raises(HarnessError) as refused:
            record_approval(self.session, approval, True)
        assert refused.value.code == "approval_not_pending"
        assert self.session.thread().count() == before

    def goes_on(self) -> None:
        for prompt in ("", "next", "more"):
            self.runtime.send(self.session, prompt)

    def cities_sent(self) -> list[str]:
        return [
            call["arguments"]["city"]
            for message in self.requests[-1].messages
            for call in message.get("tool_calls") or []
        ]


#: Where the question stands: in the step, or in a row of its own under the call's id.
QUESTIONS: dict[str, tuple[str, list[dict[str, Any]]]] = {
    "in-the-step": ("apr_2", [a_step([PARIS], "apr_2")]),
    "in-its-own-row": (
        "weather",
        [a_step([PARIS]), {"type": "tool_approval_request", "approvals": [{"id": "weather"}]}],
    ),
}


@pytest.mark.parametrize("question", sorted(QUESTIONS))
@pytest.mark.parametrize("message", [True, False], ids=["a-message-before", "no-message"])
def test_an_answer_to_the_new_question_starts_nothing(question: str, message: bool) -> None:
    approval, rows = QUESTIONS[question]
    chat = _Chat()
    chat.paris_ran()
    if message:
        chat.record({"type": "user", "content": "And now?"})
    chat.record(*rows)

    assert chat.pending() == []
    chat.refuses(approval)
    chat.record(a_stored_yes(approval))
    chat.goes_on()

    assert chat.counts == {"echo": 1}
    assert chat.cities_sent() == ["Paris"]


@pytest.mark.parametrize("question", sorted(QUESTIONS))
@pytest.mark.parametrize("stored", [False, True], ids=["refused", "stored-by-the-application"])
@pytest.mark.parametrize("copy_first", [False, True], ids=["first-call-first", "copy-first"])
def test_a_copy_of_a_waiting_call_leaves_its_question_open_and_starts_nothing(
    question: str, stored: bool, copy_first: bool
) -> None:
    approval, rows = QUESTIONS[question]
    chat = _Chat()
    chat.paris_waits()
    chat.record(*rows)

    def yes_to_the_copy() -> None:
        chat.refuses(approval)
        if stored:
            chat.record(a_stored_yes(approval))

    assert chat.pending() == ["apr_1"]
    if copy_first:
        yes_to_the_copy()
        assert chat.pending() == ["apr_1"]
    record_approval(chat.session, "apr_1", True)
    chat.runtime.send(chat.session, "")
    assert chat.counts == {"echo": 1}
    if not copy_first:
        yes_to_the_copy()
    chat.goes_on()

    assert chat.counts == {"echo": 1}
    assert chat.cities_sent() == ["Paris"]


def test_a_copy_that_says_the_harness_recorded_it_is_a_copy_all_the_same() -> None:
    chat = _Chat()
    chat.paris_waits()
    chat.record({**a_step([PARIS], "apr_2"), "harness": True})

    assert chat.pending() == ["apr_1"]
    chat.refuses("apr_2")
    record_approval(chat.session, "apr_1", True)
    chat.goes_on()

    assert chat.counts == {"echo": 1}
    assert chat.cities_sent() == ["Paris"]


def test_a_second_copy_under_the_same_new_question_starts_nothing_either() -> None:
    chat = _Chat()
    chat.paris_ran()
    chat.record(a_step([PARIS], "apr_2"), a_step([PARIS], "apr_2"))

    assert chat.pending() == []
    chat.refuses("apr_2")
    chat.record(a_stored_yes("apr_2"))
    chat.goes_on()

    assert chat.counts == {"echo": 1}


def test_a_call_asked_again_while_it_runs_does_not_run_again() -> None:
    chat = _Chat()
    chat.echo.meanwhile = lambda: chat.record(a_step([PARIS], "apr_2"))
    chat.paris_ran()

    assert chat.pending() == []
    chat.refuses("apr_2")
    chat.record(a_stored_yes("apr_2"))
    chat.goes_on()

    assert chat.counts == {"echo": 1}


def test_another_call_beside_the_copy_waits_for_its_own_yes() -> None:
    chat = _Chat()
    chat.paris_ran()
    chat.record(a_step([PARIS, ROME], "apr_paris", "apr_rome"))

    assert chat.pending() == ["apr_rome"]
    chat.refuses("apr_paris")
    record_approval(chat.session, "apr_rome", True)
    chat.goes_on()

    assert chat.counts == {"echo": 2}
    assert chat.cities_sent() == ["Paris", "Rome"]


def test_one_question_for_the_copy_and_another_call_starts_neither() -> None:
    chat = _Chat()
    chat.paris_ran()
    chat.record(a_step([PARIS, ROME], "apr_2"))

    assert chat.pending() == []
    chat.refuses("apr_2")
    chat.record(a_stored_yes("apr_2"))
    chat.goes_on()

    assert chat.counts == {"echo": 1}


def test_an_earlier_question_still_waits_behind_a_copy() -> None:
    chat = _Chat()
    chat.paris_ran()
    chat.record(a_step([ROME], "apr_rome"), a_step([PARIS], "apr_2"))

    assert chat.pending() == ["apr_rome"]
    chat.refuses("apr_2")
    record_approval(chat.session, "apr_rome", True)
    chat.goes_on()

    assert chat.counts == {"echo": 2}
