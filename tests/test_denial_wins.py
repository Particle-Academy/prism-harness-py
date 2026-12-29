"""Any deny recorded for an approval is final.

On write and on read: a deny is final, so an approve after a deny is refused
and records nothing, and a deny after an approve revokes it; a re-sent
identical decision records nothing. The resolver asks whether any deny exists for the approval,
so a decision pair already in the thread, or two writes that race, read the
same way. Entered at the public seam (``send``, ``record_approval``,
``Thread.record``); the model is scripted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once, refuses_approval, refuses_decision

from prism_harness import HarnessError, LlmRequest, LlmToolCall, Session, record_approval


def decision_rows(session: Session, approval: str) -> int:
    return sum(
        1
        for entry in session.thread().messages()
        if entry.message["type"] == "tool_result" and not entry.message["tool_results"]
        for decision in entry.message.get("tool_approval_responses", [])
        if decision["approval_id"] == approval
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [(False, True), (True, False)],
    ids=["deny-then-approve", "approve-then-deny"],
)
def test_in_one_batch_a_deny_is_final_whichever_came_first(first: bool, second: bool) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, first, None if first else "no")
    if second:
        refuses_approval(session, approval)
    else:
        record_approval(session, approval, False, "no")
    runtime.send(session, "")
    runtime.send(session, "")

    assert counts == {}


def test_an_approve_after_a_failed_turn_does_not_lift_a_deny() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, False, "no")
    with pytest.raises(HarnessError):
        runtime.send(session, "", ["not-a-tool"])
    refuses_approval(session, approval)
    runtime.send(session, "")

    assert counts == {}
    assert decision_rows(session, approval) == 1


@pytest.mark.parametrize("reason", ["Too expensive.", None], ids=["a-reason", "no-reason"])
@pytest.mark.parametrize("acted_on", [False, True], ids=["before-a-send", "after-a-send"])
def test_a_denial_and_its_reason_stay_when_an_approve_is_refused(
    reason: str | None, acted_on: bool
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    call = LlmToolCall("p", "echo", {"value": "P"})
    runtime = guarded_runtime(once([call], requests), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, False, reason)
    if acted_on:
        runtime.send(session, "")
    refuses_approval(session, approval)
    # The same denial, sent again, is no error and stores nothing.
    record_approval(session, approval, False, reason)
    runtime.send(session, "next")

    assert counts == {}
    assert decision_rows(session, approval) == 1
    assert [
        entry["result"]
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
    ] == [reason or "User denied tool execution"]


@pytest.mark.parametrize(
    ("first", "second"),
    [(False, True), (True, False)],
    ids=["deny-then-approve", "approve-then-deny"],
)
def test_a_decision_pair_already_in_the_thread_is_read_deny_wins(first: bool, second: bool) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    session.thread().record(
        [
            {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [
                    {"approval_id": approval, "approved": verdict, "reason": None}
                ],
            }
            for verdict in (first, second)
        ]
    )
    runtime.send(session, "")
    runtime.send(session, "")

    assert counts == {}


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
def test_a_resent_identical_decision_records_nothing(approved: bool) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, approved, None if approved else "no")
    record_approval(session, approval, approved, None if approved else "no")

    assert decision_rows(session, approval) == 1
    runtime.send(session, "")
    assert counts.get("echo", 0) == (1 if approved else 0)


def test_a_deny_after_the_step_was_resolved_runs_nothing_more() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)
    runtime.send(session, "")
    stored = [entry.message for entry in session.thread().messages()]
    refuses_decision(session, approval, False)
    assert [entry.message for entry in session.thread().messages()] == stored
    runtime.send(session, "")

    assert counts == {"echo": 1}


def a_stored_call(*calls: str, given: bool | None = None, result: str | None = None) -> Session:
    """A step the application recorded, asking about each call of ``echo``."""
    session = a_session("guarded")
    rows: list[dict[str, Any]] = [
        {"type": "user", "content": "go"},
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call, "name": "echo", "arguments": {"value": str(at)}}
                for at, call in enumerate(calls)
            ],
            "tool_approval_requests": [
                {"approval_id": f"apr_{at}", "tool_call_id": call, "arguments_format": 1}
                for at, call in enumerate(calls)
            ],
            "harness_tool_names": ["echo", "shout"],
        },
    ]
    if given is not None:
        answer = {"approval_id": "apr_0", "approved": given, "reason": None}
        rows.append(
            {"type": "tool_result", "tool_results": [], "tool_approval_responses": [answer]}
        )
    if result is not None:
        entry = {
            "tool_call_id": calls[0],
            "tool_name": "echo",
            "args": {"value": "0"},
            "result": result,
        }
        rows.append({"type": "tool_result", "tool_results": [entry]})
    session.thread().record(rows)
    return session


MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


@pytest.mark.parametrize(
    ("session", "text", "stored", "refused"),
    [
        # An approved call with a result of its own: the denial is refused.
        (lambda: a_stored_call("p", given=True, result="by the app"), "by the app", 0, False),
        # Approved with no record of a start, so it may have run.
        (lambda: a_stored_call("p", given=True), f"{MAY_HAVE_RUN}. late", 1, True),
        # The same where two calls share an id.
        (lambda: a_stored_call("p", "p", given=True), f"{MAY_HAVE_RUN}. late", 1, True),
        # Never approved, and it may have run.
        (lambda: a_stored_call("", ""), MAY_HAVE_RUN, 1, True),
        # Never approved, and the conversation went on without an answer: the later
        # no is read.
        (lambda: a_stored_call("p"), "late", 1, True),
        # Never approved: the application answered it itself.
        (lambda: a_stored_call("p", result="by the app"), "by the app", 1, True),
    ],
    ids=[
        "approved-with-a-result",
        "approved-earlier-may-have-run",
        "approved-shares-an-id",
        "not-approved-may-have-run",
        "not-approved-no-answer",
        "not-approved-with-a-result",
    ],
)
def test_an_approve_after_a_late_deny_runs_nothing(
    session: Callable[[], Session], text: str, stored: int, refused: bool
) -> None:
    talk = session()
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([], requests), counts)
    runtime.send(talk, "")
    runtime.send(talk, "")

    before = len(talk.thread().messages())
    if refused:
        record_approval(talk, "apr_0", False, "late")
        assert len(talk.thread().messages()) - before == stored
        refuses_approval(talk, "apr_0")
    else:
        refuses_decision(talk, "apr_0", False)
        record_approval(talk, "apr_0", True)
        assert len(talk.thread().messages()) == before
    runtime.send(talk, "")
    runtime.send(talk, "next")

    assert counts == {}
    read = [
        entry["result"]
        for message in requests[-1].messages
        for entry in message.get("tool_results") or []
        if entry["args"]["value"] == "0"
    ]
    assert read == [text]


def test_an_approve_never_acted_on_then_a_deny_runs_nothing() -> None:
    # (d): the approve is stored, a turn fails before acting on it, then a
    # deny arrives. A call a person denied never runs.
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})]), counts)

    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)
    with pytest.raises(HarnessError):
        # Refused before any decision is acted on.
        runtime.send(session, "", ["not-a-tool"])
    record_approval(session, approval, False, "no")
    runtime.send(session, "")
    runtime.send(session, "")

    assert counts == {}
