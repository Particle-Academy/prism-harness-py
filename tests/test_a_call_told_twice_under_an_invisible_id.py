"""A reply that tells one call twice.

The id says that it is one call, also when none of its characters is visible: such a
reply runs the call once, and one whose id can be read is refused whole.
Calls without an id are calls of their own.
"""

from __future__ import annotations

import pytest
from test_calls_without_an_id_are_sent import Talk

from prism_harness import HarnessError, LlmToolCall

SPACE, HIDDEN = " ", "\u200b"


def told(*calls: tuple[str, str]) -> dict[str, int]:
    """How often the tool ran for a reply with these calls, each its id and its value."""
    talk = Talk(*(LlmToolCall(call_id, "shout", {"value": value}) for call_id, value in calls))
    talk.send("go")
    return talk.ran


def test_a_reply_with_the_same_visible_id_twice_is_refused_whole() -> None:
    call = LlmToolCall("c1", "shout", {"value": "a"})
    talk = Talk(call, call)
    with pytest.raises(HarnessError) as refused:
        talk.send("go")
    assert refused.value.code == "duplicate_tool_call_id"
    assert [row["type"] for row in talk.rows()] == ["user"]
    assert talk.ran == {}


@pytest.mark.parametrize("call_id", [SPACE, HIDDEN], ids=["space", "hidden"])
def test_the_same_call_told_twice_runs_once(call_id: str) -> None:
    assert told((call_id, "a"), (call_id, "a")) == {"shout": 1}


@pytest.mark.parametrize(
    "calls",
    [((SPACE, "a"), (HIDDEN, "a")), ((SPACE, "a"), (SPACE, "b")), (("", "a"), ("", "a"))],
    ids=["two-ids", "other-arguments", "no-id"],
)
def test_two_calls_run_twice(calls: tuple[tuple[str, str], ...]) -> None:
    assert told(*calls) == {"shout": 2}
