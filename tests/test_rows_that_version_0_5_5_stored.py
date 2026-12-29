"""A conversation that version 0.5.5 stored goes on in this version.

That version wrote who stored each row: the harness, the application, or a person's
answer. It wrote a start only for a call a person approved, and a step recorded by the
application does not say which tools it was offered.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_calls_without_an_id_are_sent import MAY_HAVE_RUN, Talk
from test_which_result_a_call_reads import answers
from written_by_0_5_5 import APPLICATION, DECISION, HARNESS, write

from prism_harness.thread_rows import (
    UNREADABLE_ANSWER,
    ToolCallInput,
    assistant_row,
    tool_result_row,
)

GO = {"type": "user", "content": "go"}
ASKED = ToolCallInput("a", "echo", {"value": 10})
FREE = ToolCallInput("b", "shout", {"value": 20})
QUESTION = {"approval_id": "apr_1", "tool_call_id": "a", "arguments_format": 1}
BY = pytest.mark.parametrize("by", [HARNESS, APPLICATION], ids=["harness", "application"])


def stored(*calls: ToolCallInput, by: dict[str, Any]) -> Talk:
    """The step as that version left it when the process ended, or when it asked."""
    talk = Talk()
    talk._before = 0
    questions = [QUESTION] if ASKED in calls else []
    step = assistant_row("", list(calls), None, questions)
    if questions and by == HARNESS:
        step["harness_tool_names"] = ["echo", "shout"]
    write(talk.session, GO, step, by=by, run_id="run_0_5_5" if by == HARNESS else None)
    return talk


def answered(talk: Talk, approved: bool, reason: str | None = None) -> None:
    """The row that ``record_approval`` of version 0.5.5 stored."""
    answer = {"approval_id": "apr_1", "approved": approved, "reason": reason}
    write(talk.session, tool_result_row([], [answer]), by=DECISION)


def reads(talk: Talk) -> list[str]:
    """What each call reads in the last request, after two more messages."""
    talk.send("next")
    talk.send("more")
    return [text for _, text in answers(talk.requests[-1])]


@BY
@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["empty-turn", "message"])
def test_a_stored_yes_runs_its_call_once(by: dict[str, Any], prompt: str) -> None:
    talk = stored(ASKED, by=by)
    answered(talk, True)
    talk.send(prompt)
    assert talk.ran == {"echo": 1}
    talk.send("")
    assert reads(talk) == ["echo:10"]
    assert talk.ran == {"echo": 1}


@BY
@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["empty-turn", "message"])
def test_a_stored_no_is_read_and_nothing_runs(by: dict[str, Any], prompt: str) -> None:
    talk = stored(ASKED, by=by)
    answered(talk, False, "Too expensive.")
    talk.send(prompt)
    assert reads(talk) == ["Too expensive."]
    assert talk.ran == {}


def test_a_message_without_an_answer_to_a_step_of_the_application() -> None:
    talk = stored(ASKED, by=APPLICATION)
    assert reads(talk) == ["No approval response provided"]
    talk.send("")
    assert talk.ran == {}


def test_a_call_that_asked_nobody_and_has_no_result_may_have_run() -> None:
    """Version 0.5.5 did not write that it started such a call."""
    talk = stored(FREE, by=HARNESS)
    talk.send("")
    assert reads(talk) == [MAY_HAVE_RUN]
    assert talk.ran == {}


def test_such_a_call_beside_one_with_a_yes() -> None:
    talk = stored(ASKED, FREE, by=HARNESS)
    answered(talk, True)
    talk.send("")
    talk.send("")
    assert reads(talk) == ["echo:10", MAY_HAVE_RUN]
    assert talk.ran == {"echo": 1}


@BY
def test_an_entry_that_is_no_object_may_have_been_an_answer(by: dict[str, Any]) -> None:
    talk = stored(ASKED, by=by)
    answered(talk, True)
    thread = talk.session.thread()
    held = thread._store.get(thread._key)
    assert held is not None
    thread._store.put(thread._key, {**held, "messages": [*held["messages"], None]})
    talk.send("")
    assert reads(talk) == [UNREADABLE_ANSWER if by == HARNESS else MAY_HAVE_RUN]
    assert talk.ran == {}
