"""A structured reply can hold a document and tool calls. The calls come first: the turn is not
over while one waits for a person, and a later reply gives the document. The tools count their
own runs.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime

from prism_harness import (
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    Session,
    StructuredAgentResponse,
    record_approval,
)

SCHEMA: dict[str, Any] = {
    "name": "profile",
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
}
WAITS = LlmToolCall("call_w", "echo", {"value": "w"})
FREE = LlmToolCall("call_f", "shout", {"value": "f"})


class _Model:
    """Gives a document and the calls first, and another document after that."""

    def __init__(self, finish: str, calls: list[LlmToolCall]) -> None:
        self.finish, self.calls = finish, calls
        self.requests: list[LlmRequest] = []

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if len(self.requests) == 1:
            return LlmResponse(
                text='{"title": "early"}',
                finish_reason=self.finish,
                tool_calls=self.calls,
                structured={"title": "early"},
            )
        return LlmResponse(
            text='{"title": "late"}', finish_reason="stop", structured={"title": "late"}
        )

    def read(self) -> dict[str, Any]:
        """What the model reads as results in the last request."""
        return _results(self.requests[-1].messages)


def _results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        entry["tool_call_id"]: entry["result"]
        for row in rows
        for entry in row.get("tool_results") or []
    }


def _stored(session: Session) -> dict[str, Any]:
    return _results([row.message for row in session.thread().messages()])


@pytest.mark.parametrize("finish", ["stop", "tool_calls"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-one-that-ran"])
@pytest.mark.parametrize("approved", [True, False], ids=["yes", "no"])
def test_a_call_that_waits_keeps_the_turn_open(finish: str, beside: bool, approved: bool) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    model = _Model(finish, [FREE, WAITS] if beside else [WAITS])
    runtime = guarded_runtime(model, counts)
    waiting = runtime.send_structured(session, "go", SCHEMA)

    ran = {"shout": 1} if beside else {}
    done = {"call_f": "shout:f"} if beside else {}
    assert isinstance(waiting, StructuredAgentResponse)
    assert (waiting.finish_reason, waiting.structured) == ("awaiting_approval", None)
    assert (counts, _stored(session), len(model.requests)) == (ran, done, 1)
    [question] = waiting.pending_approvals
    assert (question.tool, question.tool_call_id) == ("echo", "call_w")

    # The question is kept, and its answer decides what the model reads.
    record_approval(session, question.id, approved)
    ended = runtime.send_structured(session, "", SCHEMA)
    assert counts == ({**ran, "echo": 1} if approved else ran)
    said = "echo:w" if approved else "User denied tool execution"
    assert model.read() == {**done, "call_w": said}
    assert (ended.finish_reason, ended.structured) == ("stop", {"title": "late"})


def test_after_a_call_that_ran_the_document_of_the_next_reply_counts() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    model = _Model("stop", [FREE])
    ended = guarded_runtime(model, counts).send_structured(session, "go", SCHEMA)

    assert (counts, _stored(session)) == ({"shout": 1}, {"call_f": "shout:f"})
    assert (model.read(), len(model.requests)) == ({"call_f": "shout:f"}, 2)
    assert (ended.finish_reason, ended.structured) == ("stop", {"title": "late"})
    assert list(ended.pending_approvals) == []
