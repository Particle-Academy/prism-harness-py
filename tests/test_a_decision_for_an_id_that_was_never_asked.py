"""A decision is recorded only for a question the conversation holds."""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once

from prism_harness import HarnessError, LlmRequest, Session, record_approval

GO = {"type": "user", "content": "go"}
CALL = {"id": "c1", "name": "echo", "arguments": {"value": "x"}}


def a_step(asked: str | None) -> dict[str, Any]:
    questions = [{"approval_id": asked, "tool_call_id": "c1", "arguments_format": 1}]
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [CALL],
        **({"tool_approval_requests": questions, "harness_tool_names": ["echo"]} if asked else {}),
    }


def said(session: Session, approval: str, approved: bool) -> str:
    """The code the decision is refused with, or how many rows it stored."""
    before = session.thread().count()
    try:
        record_approval(session, approval, approved, None if approved else "Too expensive.")
    except HarnessError as error:
        assert session.thread().count() == before
        return error.code
    return f"stored {session.thread().count() - before}"


def what_the_model_reads(session: Session, ran: dict[str, int]) -> list[str]:
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([], requests), ran)
    runtime.send(session, "")
    runtime.send(session, "next")
    return [str(r["result"]) for m in requests[-1].messages for r in m.get("tool_results") or []]


@pytest.mark.parametrize("too_early", [True, False], ids=["yes", "no"])
def test_a_decision_before_its_question_does_not_take_the_place_of_the_real_one(
    too_early: bool,
) -> None:
    session, ran = a_session("guarded"), dict[str, int]()
    session.thread().record([GO])
    first = said(session, "apr_1", too_early)
    session.thread().record([a_step("apr_1")])
    second = said(session, "apr_1", True)

    assert (first, second, what_the_model_reads(session, ran), ran) == (
        "approval_not_pending",
        "stored 1",
        ["echo:x"],
        {"echo": 1},
    )


def stored_before_the_question(early: bool, step_too: bool = True) -> Session:
    """A decision and then its question, as 0.5.4 stored them. The step is recorded
    after the update unless ``step_too``."""
    session = a_session("guarded")
    decision = {"approval_id": "apr_1", "approved": early, "reason": None}
    row = {"type": "tool_result", "tool_results": [], "tool_approval_responses": [decision]}
    messages = [GO, row, *([a_step("apr_1")] if step_too else [])]
    thread = session.thread()
    thread._store.put(
        thread._key,
        {
            "messages": [
                {"position": at, "message": message, "run_id": None, "recorded_at": ""}
                for at, message in enumerate(messages, 1)
            ]
        },
    )
    if not step_too:
        thread.record([a_step("apr_1")])
    return session


@pytest.mark.parametrize("step_too", [True, False], ids=["step-before", "step-after"])
def test_after_a_yes_stored_too_early_the_real_yes_runs_the_call_once(step_too: bool) -> None:
    session, ran = stored_before_the_question(True, step_too), dict[str, int]()
    real = said(session, "apr_1", True)

    assert (real, what_the_model_reads(session, ran), ran) == ("stored 1", ["echo:x"], {"echo": 1})


def test_after_a_yes_stored_too_early_the_real_no_stops_the_call() -> None:
    session, ran = stored_before_the_question(True), dict[str, int]()
    real = said(session, "apr_1", False)

    assert (real, what_the_model_reads(session, ran), ran) == ("stored 1", ["Too expensive."], {})


def test_a_no_stored_too_early_still_stops_the_call() -> None:
    session, ran = stored_before_the_question(False), dict[str, int]()
    real = said(session, "apr_1", True)
    [read] = what_the_model_reads(session, ran)

    assert (real, ran) == ("approval_not_pending", {})
    assert "echo:x" not in read


def test_a_yes_stored_too_early_is_no_answer_when_nobody_answers() -> None:
    session, ran = stored_before_the_question(True), dict[str, int]()

    assert (what_the_model_reads(session, ran), ran) == (["No approval response provided"], {})


@pytest.mark.parametrize("approved", [True, False], ids=["yes", "no"])
def test_a_decision_under_another_id_is_refused_and_the_question_stays_open(approved: bool) -> None:
    """The id of the call is not the id of the question."""
    session, ran = a_session("guarded"), dict[str, int]()
    session.thread().record([GO, a_step("apr_1")])
    wrong = said(session, "c1", approved)
    right = said(session, "apr_1", True)

    assert (wrong, right, what_the_model_reads(session, ran), ran) == (
        "approval_not_pending",
        "stored 1",
        ["echo:x"],
        {"echo": 1},
    )


def test_a_yes_before_the_question_row_of_0_1_0_is_refused() -> None:
    """0.1.0 stored the question in a row of its own, under the id of the call."""
    session, ran = a_session("guarded"), dict[str, int]()
    session.thread().record([GO, a_step(None)])
    first = said(session, "c1", True)
    asked = {"id": "c1", "tool": "echo", "arguments": {"value": "x"}}
    session.thread().record([{"type": "tool_approval_request", "approvals": [asked]}])
    second = said(session, "c1", True)

    assert (first, second, what_the_model_reads(session, ran), ran) == (
        "approval_not_pending",
        "stored 1",
        ["echo:x"],
        {"echo": 1},
    )


@pytest.mark.parametrize(("again", "stored"), [(True, "stored 0"), (False, "stored 1")])
def test_control_an_id_that_was_asked_and_answered_stays_known_without_its_step(
    again: bool, stored: str
) -> None:
    session = a_session("guarded")
    session.thread().record([GO, a_step("apr_1")])
    assert said(session, "apr_1", True) == "stored 1"
    thread = session.thread()
    rows = (thread._store.get(thread._key) or {})["messages"]
    thread._store.put(thread._key, {"messages": [r for r in rows if r["position"] != 2]})

    assert said(session, "apr_1", again) == stored


@pytest.mark.parametrize("blank", ["", "  ", "\u200b"], ids=["empty", "spaces", "invisible"])
def test_a_no_that_names_no_question_stops_each_step_it_is_given_in(blank: str) -> None:
    session, ran = a_session("guarded"), dict[str, int]()
    for number in ("1", "2"):
        step = a_step(f"apr_{number}")
        step["tool_calls"] = [{**CALL, "id": f"c{number}"}]
        step["tool_approval_requests"][0]["tool_call_id"] = f"c{number}"
        session.thread().record([GO, step])
        no = said(session, blank, False)
        yes = said(session, f"apr_{number}", True)
        read = what_the_model_reads(session, ran)

        assert (number, no, yes, ran) == (number, "stored 1", "stored 1", {})
        assert "echo:x" not in read


def test_control_a_question_of_a_replaced_step_still_takes_a_decision() -> None:
    session = a_session("guarded")
    session.thread().record([GO, a_step("apr_1"), {"type": "user", "content": "never mind"}])
    assert said(session, "apr_1", True) == "stored 1"
