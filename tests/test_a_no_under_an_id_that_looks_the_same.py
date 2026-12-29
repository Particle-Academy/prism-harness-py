"""A no whose approval id only looks like the one a person was asked under stops the call.

A yes counts for the exact id alone. The no stops the call whether it comes before
the yes or after it, and the model reads its reason. A no that names no question of
the conversation stops every call of the step that waits, and the model reads that it
is not clear whether the call may run.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once
from written_by_0_5_5 import APPLICATION, write

from prism_harness import LlmRequest, LlmToolCall, Session, record_approval

NO = "not this week"
UNREADABLE = "a question or an answer stored for this step cannot be read"
ALIKE = [
    pytest.param(lambda approval: f"{approval} ", id="a-space"),
    pytest.param(lambda approval: f"\u200b{approval}", id="an-invisible-character"),
]


def decisions(session: Session, *given: tuple[str, bool, str | None]) -> None:
    """Decisions as an application stores them itself."""
    session.thread().record(
        [
            {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [
                    {"approval_id": approval, "approved": approved, "reason": reason}
                ],
            }
            for approval, approved, reason in given
        ]
    )


@pytest.mark.parametrize("no_first", [True, False], ids=["no-then-yes", "yes-then-no"])
@pytest.mark.parametrize("alike", ALIKE)
def test_a_no_beside_the_exact_yes(alike: object, no_first: bool) -> None:
    assert callable(alike)
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})], requests), counts)
    approval = runtime.send(session, "go").pending_approvals[0].id

    if no_first:
        decisions(session, (alike(approval), False, NO))
    record_approval(session, approval, True)
    if not no_first:
        decisions(session, (alike(approval), False, NO))
    runtime.send(session, "")
    runtime.send(session, "next")

    assert counts == {}
    results = [r for m in requests[-1].messages for r in m.get("tool_results") or []]
    assert [str(result["result"]) for result in results] == [NO]


@pytest.mark.parametrize("alike", ALIKE)
def test_a_yes_under_such_an_id_runs_nothing(alike: object) -> None:
    assert callable(alike)
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)
    approval = runtime.send(session, "go").pending_approvals[0].id
    decisions(session, (alike(approval), True, None))
    runtime.send(session, "")
    runtime.send(session, "")
    assert counts == {}


def test_a_no_that_names_no_question_stops_the_waiting_call() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)
    approval = runtime.send(session, "go").pending_approvals[0].id
    decisions(session, (f"{approval}x", False, NO))
    record_approval(session, approval, True)
    runtime.send(session, "")
    assert counts == {}


def beside_a_yes(
    row: Callable[[str], dict[str, Any]],
    before: dict[str, Any] | None = None,
    by_0_5_5: bool = False,
) -> tuple[dict[str, int], str]:
    """One approved call with this row stored behind its yes, by the application or as
    version 0.5.5 stored it: what ran, and what the model reads in both requests that
    follow."""
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    if before is not None:
        session.thread().record([before])
    client = once([LlmToolCall("p", "echo", {"value": "P"})], requests)
    runtime = guarded_runtime(client, counts)
    [pending] = runtime.send(session, "go").pending_approvals
    record_approval(session, pending.id, True)
    if by_0_5_5:
        write(session, row(pending.id), by=APPLICATION, run_id=None)
    else:
        session.thread().record([row(pending.id)])
    runtime.send(session, "")
    runtime.send(session, "next")
    first, second = (
        [str(r["result"]) for m in request.messages for r in m.get("tool_results") or []]
        for request in requests[1:]
    )
    assert first == second
    [text] = first
    return counts, text


def an_answer(approval: Any, approved: bool = False) -> dict[str, Any]:
    given = {"approval_id": approval, "approved": approved, "reason": None if approved else NO}
    return {"type": "tool_result", "tool_results": [], "tool_approval_responses": [given]}


SYSTEM: dict[str, Any] = {"type": "system", "content": "Be brief."}
RESULTS: dict[str, Any] = {"type": "tool_result", "tool_results": []}
AN_ANSWER: dict[str, Any] = {
    "type": "tool_approval_response",
    "approval_id": "another",
    "approved": True,
}


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(lambda own: an_answer(f"{own[:9]}\u200b{own[9:]}"), id="in-the-middle"),
        pytest.param(lambda own: an_answer(own.upper()), id="another-case"),
        pytest.param(lambda own: an_answer(own[:-1]), id="cut-off"),
        pytest.param(lambda own: an_answer("no"), id="another-text"),
        pytest.param(lambda own: an_answer(f"apr_{0:032x}"), id="of-another-conversation"),
        pytest.param(lambda own: {**SYSTEM, "approval_id": "", "approved": None}, id="no-id"),
        pytest.param(
            lambda own: {**SYSTEM, "tool_approval_responses": [{"approved": False}]},
            id="in-a-list-of-a-system-row",
        ),
        pytest.param(
            lambda own: {**AN_ANSWER, "tool_approval_responses": [{"approval_id": own[:-1]}]},
            id="in-a-list-of-an-answer-row",
        ),
        pytest.param(
            lambda own: {"type": "tool_approval_request", "approval_id": "no", "approved": 0},
            id="on-a-request-row",
        ),
    ],
)
def test_the_model_reads_that_it_is_not_clear(row: Callable[[str], dict[str, Any]]) -> None:
    counts, text = beside_a_yes(row)
    assert counts == {}
    assert UNREADABLE in text


def test_so_it_does_beside_a_number_that_version_0_5_5_stored() -> None:
    counts, text = beside_a_yes(lambda _: an_answer(5), by_0_5_5=True)
    assert counts == {}
    assert UNREADABLE in text


@pytest.mark.parametrize("by_call", [False, True], ids=["of-the-question", "of-the-call"])
@pytest.mark.parametrize(
    "row",
    [
        pytest.param(lambda no: {**RESULTS, **no}, id="on-a-result-row"),
        pytest.param(lambda no: {**SYSTEM, **no}, id="on-a-system-row"),
        pytest.param(lambda no: {**SYSTEM, "tool_approval_responses": [no]}, id="in-its-list"),
        pytest.param(
            lambda no: {**AN_ANSWER, "tool_approval_responses": [no]},
            id="in-the-list-of-an-answer-row",
        ),
        pytest.param(lambda no: {"type": "tool_approval_request", **no}, id="on-a-request-row"),
    ],
)
def test_the_reason_of_a_no_in_another_place_is_read(
    row: Callable[[dict[str, Any]], dict[str, Any]], by_call: bool
) -> None:
    def said(own: str) -> dict[str, Any]:
        return row({"approval_id": "p" if by_call else own, "approved": False, "reason": NO})

    assert beside_a_yes(said) == ({}, NO)


def test_a_no_under_the_id_of_the_call_stops_it_and_its_reason_is_read() -> None:
    assert beside_a_yes(lambda _: an_answer("p")) == ({}, NO)
    # Also where an answer under that id was stored before the step.
    assert beside_a_yes(lambda _: an_answer("p"), an_answer("p", True)) == ({}, NO)


def always(row: dict[str, Any]) -> Callable[[str], dict[str, Any]]:
    """The same row, whatever id the question has."""
    return lambda _: row


@pytest.mark.parametrize("value", ["false", 0, None, 1, "true", ""])
def test_every_value_but_true_is_a_no_wherever_it_stands(value: Any) -> None:
    for approval in ("p", "nobody asked"):
        said = {"approval_id": approval, "approved": value}
        for row in (
            {**RESULTS, "tool_approval_responses": [said]},
            {**SYSTEM, "tool_approval_responses": [said]},
            {**AN_ANSWER, "tool_approval_responses": [said]},
            {**RESULTS, **said},
            {**SYSTEM, **said},
            {**AN_ANSWER, **said},
        ):
            counts, _ = beside_a_yes(always(row))
            assert (row, counts) == (row, {})


@pytest.mark.parametrize(
    ("row", "before"),
    [
        pytest.param(lambda own: an_answer("no", True), None, id="a-yes"),
        pytest.param(lambda own: an_answer("old"), an_answer("old", True), id="answered-before"),
        pytest.param(lambda own: {**SYSTEM, "approved": False}, None, id="a-system-row"),
        pytest.param(lambda own: {**RESULTS, "approved": False}, None, id="a-result-row"),
        pytest.param(
            lambda own: {**SYSTEM, "approval_id": own, "approved": True}, None, id="a-copied-yes"
        ),
    ],
)
def test_control_a_row_that_says_nothing_about_the_call(
    row: Callable[[str], dict[str, Any]], before: dict[str, Any] | None
) -> None:
    assert beside_a_yes(row, before) == ({"echo": 1}, "echo:P")
