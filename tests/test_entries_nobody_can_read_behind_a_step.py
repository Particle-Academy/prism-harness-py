"""A start or a result that is stored behind a step in a form nobody can read.

The call it could be about does not run on its approval, and the model reads that it
may have run. An entry that names another call says nothing about this one.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest
from test_calls_without_an_id_are_sent import MAY_HAVE_RUN, Ending, Gone, Talk
from test_runtime import a_session, guarded_runtime, refuses_decision
from test_which_result_a_call_reads import answers, result

from prism_harness import LlmRequest, LlmResponse, LlmToolCall, record_approval

NOBODY = "No approval response provided"


def rewrite(talk: Talk, change: Callable[[list[dict[str, Any]]], None]) -> None:
    """Changes the stored rows, as another writer or a damaged store could."""
    thread = talk.session.thread()
    stored = thread._store.get(thread._key)
    assert stored is not None
    rows = deepcopy(stored["messages"])
    change([row["message"] for row in rows])
    thread._store.put(thread._key, {**stored, "messages": rows})


def the_start(rows: list[dict[str, Any]]) -> dict[str, Any]:
    [row] = [row for row in rows if "harness_started" in row]
    return row


def reads(talk: Talk) -> list[str]:
    """What each call reads in both requests that follow."""
    talk.requests = []
    talk.send("next")
    talk.send("more")
    kinds = ("user", "assistant", "system", "tool_result")
    first, second = (
        # A client sends no row of a type it does not know.
        [
            text
            for _, text in answers(
                replace(request, messages=[m for m in request.messages if m["type"] in kinds])
            )
        ]
        for request in talk.requests
    )
    assert first == second
    return first


def a_started_call(*more: LlmToolCall) -> Talk:
    """The person says yes, and the process ends while the first tool runs."""
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}), *more, echo=Ending)
    talk.send("go")
    talk.decide(True)
    with pytest.raises(Gone):
        talk.send("")
    return talk


def without(row: dict[str, Any], *keys: str) -> None:
    for key in keys:
        del row[key]


DAMAGE = [
    pytest.param(lambda row: row.update(harness_started=None), id="null"),
    pytest.param(lambda row: row.update(harness_started={}), id="empty"),
    pytest.param(lambda row: row.update(harness_started="a"), id="a-text"),
    pytest.param(lambda row: without(row["harness_started"], "tool_call_id"), id="no-call-id"),
    pytest.param(lambda row: without(row, "harness_answers_step"), id="no-step"),
    pytest.param(lambda row: row.update(harness_answers_step={"position": "2"}), id="a-text-step"),
    pytest.param(lambda row: row.update(type="note"), id="another-type"),
]


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_call_whose_start_is_damaged_does_not_run_again(
    damage: Callable[[dict[str, Any]], None],
) -> None:
    talk = a_started_call()
    rewrite(talk, lambda rows: damage(the_start(rows)))
    with suppress(Gone):
        talk.send("")
    assert talk.ran == {"echo": 1}
    assert reads(talk) == [MAY_HAVE_RUN]


def test_a_start_that_names_no_call_counts_for_every_call_of_its_step() -> None:
    talk = a_started_call(LlmToolCall("b", "echo", {"value": 20}))
    rewrite(talk, lambda rows: the_start(rows).update(harness_started=None))
    with suppress(Gone):
        talk.send("")
    assert talk.ran == {"echo": 1}
    assert reads(talk) == [MAY_HAVE_RUN] * 2


def test_a_start_whose_question_is_about_another_call_counts_for_both() -> None:
    """The start names the other call of the step, which has a yes of its own."""
    talk = a_started_call(LlmToolCall("b", "echo", {"value": 20}))
    rewrite(talk, lambda rows: the_start(rows)["harness_started"].update(tool_call_id="b"))
    with suppress(Gone):
        talk.send("")
    assert talk.ran == {"echo": 1}
    assert reads(talk) == [MAY_HAVE_RUN] * 2


def test_control_a_start_that_can_be_read_stops_its_own_call_only() -> None:
    talk = a_started_call(LlmToolCall("b", "echo", {"value": 20}))
    with suppress(Gone):
        talk.send("")
    starts = [row["harness_started"] for row in talk.rows() if "harness_started" in row]
    assert [start["tool_call_id"] for start in starts] == ["a", "b"]
    assert talk.ran == {"echo": 2}


def test_a_no_after_such_a_start_adds_its_reason() -> None:
    talk = a_started_call()
    rewrite(talk, lambda rows: the_start(rows).update(harness_started={}))
    talk.decide(False, "Too expensive.")
    talk.send("")
    assert talk.ran == {"echo": 1}
    assert reads(talk) == [f"{MAY_HAVE_RUN}. Too expensive."]


def test_control_a_start_that_can_be_read() -> None:
    talk = a_started_call()
    talk.send("")
    assert talk.ran == {"echo": 1}
    assert reads(talk) == [MAY_HAVE_RUN]


ONE: dict[str, Any] = result("a", 10, "paid")["tool_results"][0]
ROW: dict[str, Any] = {"type": "tool_result", "tool_approval_responses": []}
LOST = [
    pytest.param({**ROW, "tool_results": [None]}, id="null-in-the-list"),
    pytest.param({**ROW, "tool_results": {"0": ONE}}, id="an-object"),
    pytest.param({**ROW, "tool_results": ONE}, id="the-entry-alone"),
    pytest.param({**ROW, "tool_results": "paid"}, id="a-text"),
    pytest.param({"type": "results", "tool_results": [ONE]}, id="another-type"),
    pytest.param(
        {"type": "tool_result", "tool_call_id": "a", "result": "paid", "tool_results": []},
        id="beside-an-empty-list",
    ),
    pytest.param({"type": "tool", "tool_call_id": "a", "result": "paid"}, id="on-another-type"),
]


@pytest.mark.parametrize("row", LOST)
def test_a_call_whose_result_cannot_be_read_does_not_run(row: dict[str, Any]) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    talk.decide(True)
    talk.session.thread().record([row])
    talk.send("")
    assert talk.ran == {}
    assert reads(talk) == [MAY_HAVE_RUN]


@pytest.mark.parametrize("row", LOST)
def test_the_no_to_such_a_call_is_read(row: dict[str, Any]) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    talk.decide(False, "Too expensive.")
    talk.session.thread().record([row])
    talk.send("")
    assert talk.ran == {}
    assert reads(talk) == ["Too expensive."]


@pytest.mark.parametrize(
    "row",
    [
        result("", 10, "paid"),
        result("", 9, "paid"),
        {"type": "tool_result", "name": "echo", "result": "paid"},
    ],
    ids=["its-arguments", "others", "the-row-itself"],
)
def test_a_result_with_an_empty_id_stops_the_call(row: dict[str, Any]) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    talk.decide(True)
    talk.session.thread().record([row])
    talk.send("")
    assert talk.ran == {}
    assert reads(talk) == ["paid"]


@pytest.mark.parametrize(
    "row",
    [
        {"type": "results", "tool_results": [{**ONE, "tool_call_id": "z"}]},
        {"type": "results", "tool_results": []},
        {"type": "results", "tool_results": [{"result": "done"}, {"label": "a line"}, None]},
        {"type": "system", "content": "Be brief.", "tool_results": None},
        {"type": "tool_result", "tool_results": None, "tool_approval_responses": []},
    ],
    ids=[
        "of-another-call",
        "an-empty-list",
        "another-type-without-ids",
        "null-in-a-system-row",
        "null-in-a-result-row",
    ],
)
def test_control_a_row_that_holds_no_result_of_the_call(row: dict[str, Any]) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    talk.decide(True)
    talk.session.thread().record([row])
    talk.send("")
    assert talk.ran == {"echo": 1}
    assert reads(talk) == ["echo:10"]


@pytest.mark.parametrize("questions", [None, {}, []], ids=["null", "an-object", "an-empty-list"])
def test_the_only_call_of_a_step_that_lost_its_question_was_never_answered(questions: Any) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    rewrite(talk, lambda rows: rows[1].update(tool_approval_requests=questions))
    talk.send("")
    assert talk.ran == {}
    assert reads(talk) == [NOBODY]


@pytest.mark.parametrize("approval", [None, 5, ["apr_1"], {}], ids=["null", "number", "list", "{}"])
def test_a_decision_under_an_id_that_is_no_text_is_refused_by_name(approval: Any) -> None:
    talk = Talk(LlmToolCall("a", "echo", {"value": 10}))
    talk.send("go")
    refuses_decision(talk.session, approval, False)
    refuses_decision(talk.session, approval, True)


def test_a_reply_without_a_list_of_calls_is_a_reply_without_calls() -> None:
    lost: Any = None

    def client(_: LlmRequest) -> LlmResponse:
        return LlmResponse(text="Done.", finish_reason="stop", tool_calls=lost)

    assert guarded_runtime(client, {}).send(a_session("guarded"), "go").text == "Done."


@pytest.mark.parametrize("first", [True, False], ids=["the-asked-one-first", "last"])
def test_an_approval_that_could_be_of_two_calls_waits_for_both(first: bool) -> None:
    """Two calls under one id, one asked about: the other's result does not answer it."""
    calls = [LlmToolCall("x", "echo", {"value": "a"}), LlmToolCall("x", "shout", {"value": "b"})]
    talk = Talk(*(calls if first else calls[::-1]))
    talk.send("go")
    [question] = [q for row in talk.rows() for q in row.get("tool_approval_requests") or []]
    record_approval(talk.session, question["approval_id"], True)
    talk.send("")
    assert talk.ran == {"shout": 1}
