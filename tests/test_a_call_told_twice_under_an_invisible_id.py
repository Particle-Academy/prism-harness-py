"""A reply that tells one call twice runs it once.

The id says that it is one call, also when none of its characters is visible.
Calls without an id are calls of their own.
"""

from __future__ import annotations

import pytest
from test_calls_without_an_id_are_sent import Talk

from prism_harness import LlmToolCall

SPACE, HIDDEN = " ", "\u200b"


def told(*calls: tuple[str, str]) -> dict[str, int]:
    """How often the tool ran for a reply with these calls, each its id and its value."""
    talk = Talk(*(LlmToolCall(call_id, "shout", {"value": value}) for call_id, value in calls))
    talk.send("go")
    return talk.ran


@pytest.mark.parametrize("call_id", ["c1", SPACE, HIDDEN], ids=["visible", "space", "hidden"])
def test_the_same_call_told_twice_runs_once(call_id: str) -> None:
    assert told((call_id, "a"), (call_id, "a")) == {"shout": 1}


@pytest.mark.parametrize(
    "calls",
    [((SPACE, "a"), (HIDDEN, "a")), ((SPACE, "a"), (SPACE, "b")), (("", "a"), ("", "a"))],
    ids=["two-ids", "other-arguments", "no-id"],
)
def test_two_calls_run_twice(calls: tuple[tuple[str, str], ...]) -> None:
    assert told(*calls) == {"shout": 2}
