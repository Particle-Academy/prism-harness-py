"""An approved call runs before the text of the next turn is stored."""

from __future__ import annotations

from test_a_call_whose_id_is_null import WAYS, Talk

from prism_harness import LlmToolCall, record_approval


@WAYS
def test_the_call_runs_first_and_the_text_follows_its_result(structured: bool) -> None:
    talk = Talk(structured, LlmToolCall("c1", "echo", {"value": "a"}))
    [question] = talk.send("go").pending_approvals
    record_approval(talk.session, question.id, True)
    talk.send("and then?")

    assert talk.ran == {"echo": 1}
    assert talk.read() == ["echo:a"]
    rows = [entry.message for entry in talk.session.thread().messages()]
    stored = [row["type"] for row in rows if row["type"] == "user" or row.get("tool_results")]
    assert stored == ["user", "tool_result", "user"]
    assert rows[-2]["content"] == "and then?"
