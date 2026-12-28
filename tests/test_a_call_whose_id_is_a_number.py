"""A client hands back a call whose id is a number, true or false.

The id counts as the text JSON has for it, and the call and its result carry that
text when they are sent again.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_a_call_whose_id_is_null import WAYS, Talk

from prism_harness import LlmToolCall, record_approval

REPEATED = "Tool call was not run because another call in this step has the same id"


@pytest.mark.parametrize(
    ("given", "text"),
    [(1, "1"), (0, "0"), (1.0, "1.0"), (1.5, "1.5"), (True, "true"), (False, "false")],
    ids=["one", "zero", "one-point-zero", "fraction", "true", "false"],
)
@pytest.mark.parametrize("tool", ["shout", "echo"], ids=["needs-nobody", "approved"])
@WAYS
def test_the_id_counts_as_its_text(given: Any, text: str, tool: str, structured: bool) -> None:
    talk = Talk(structured, LlmToolCall(given, tool, {"value": "a"}))
    pending = talk.send("go").pending_approvals
    assert [question.tool for question in pending] == (["echo"] if tool == "echo" else [])
    for question in pending:
        record_approval(talk.session, question.id, True)
        talk.send("")
    talk.send("next")

    assert talk.ran == {tool: 1}
    rows = talk.requests[-1].messages
    calls = [call["id"] for row in rows for call in row.get("tool_calls") or []]
    results = [entry for row in rows for entry in row.get("tool_results") or []]
    assert calls == [text]
    assert [(entry["tool_call_id"], entry["result"]) for entry in results] == [(text, f"{tool}:a")]


def test_a_number_and_its_text_are_one_repeated_id() -> None:
    given: Any = 1
    talk = Talk(
        False,
        LlmToolCall(given, "echo", {"value": "a"}),
        LlmToolCall("1", "echo", {"value": "b"}),
    )
    pending = talk.send("go").pending_approvals
    assert len(pending) == 2
    for question in pending:
        record_approval(talk.session, question.id, True)
    talk.send("")

    assert talk.ran == {}
    assert talk.read() == [REPEATED, REPEATED]
