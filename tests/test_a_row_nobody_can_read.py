"""A stored row that may hold a no, and that nobody can read, stops the calls it could mean."""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once

from prism_harness import LlmRequest, LlmToolCall, Session, record_approval

NO = {"approval_id": "apr", "approved": False}
UNREADABLE = "a question or an answer stored for this step cannot be read"


def an_approved_call(entry: Any) -> tuple[Session, dict[str, int], str]:
    """One approved call, with this stored behind its yes, then sent on."""
    session, counts = a_session("guarded"), dict[str, int]()
    runtime = guarded_runtime(once([LlmToolCall("c", "echo", {"value": "x"})]), counts)
    [pending] = runtime.send(session, "go").pending_approvals
    record_approval(session, pending.id, True)
    thread = session.thread()
    if isinstance(entry, dict):
        thread.record([entry])
    else:
        stored = thread._store.get(thread._key) or {}
        thread._store.put(thread._key, {**stored, "messages": [*stored["messages"], entry]})
    runtime.send(session, "")
    runtime.send(session, "next")
    [result] = [
        result["result"]
        for row in thread.messages()
        for result in row.message.get("tool_results", [])
    ]
    return session, counts, result


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "tool_approval_responses", "tool_approval_responses": [NO]},
        {"type": "tool_results", "tool_approval_responses": {"0": NO}},
        {"type": "answer", **NO},
        {"type": "answer", "approved": False},
        {"type": "answer", "approved": None, "tool": "echo"},
        "tool_approval_response",
        [NO],
        7,
    ],
    ids=[
        "a-list",
        "an-object",
        "one-answer",
        "one-answer-without-an-id",
        "one-answer-that-is-null",
        "a-text",
        "no-object",
        "a-number",
    ],
)
def test_the_call_does_not_run(entry: Any) -> None:
    _, counts, result = an_approved_call(entry)
    assert counts == {}
    assert UNREADABLE in result


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "note", "text": "called back"},
        {"type": "note", "tool_approval_responses": []},
        {"type": "log", "approval_id": "apr", "approved": True},
        {"type": "log", "approved": True},
        {"type": "log", "approval_id": "apr"},
        {"type": "system", "content": "Be careful."},
    ],
    ids=[
        "no-answers",
        "an-empty-list",
        "a-copy-of-a-yes",
        "a-copy-of-a-yes-without-an-id",
        "an-id-without-an-answer",
        "system",
    ],
)
def test_control_a_row_of_the_application_that_holds_no_no(entry: dict[str, Any]) -> None:
    _, counts, result = an_approved_call(entry)
    assert (counts, result) == ({"echo": 1}, "echo:x")


def answers_in(way: str, *given: tuple[Any, bool]) -> list[dict[str, Any]]:
    """The answers as an application stores them: in one row, in a row each, or each no
    in the form of 0.1.0. An id of ... is left out."""
    said = [
        {"approved": yes, "reason": None} | ({} if own is ... else {"approval_id": own})
        for own, yes in given
    ]
    if way == "one-row":
        return [{"type": "tool_result", "tool_results": [], "tool_approval_responses": said}]
    return [
        {"type": "tool_approval_response", **answer}
        if way == "old-row" and not answer["approved"]
        else {"type": "tool_result", "tool_results": [], "tool_approval_responses": [answer]}
        for answer in said
    ]


def after(way: str, *given: tuple[Any, bool]) -> tuple[dict[str, int], str]:
    """What ran, and what the model reads, once these answers are stored for one call.
    ASKED stands for the id the person was asked under."""
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    client = once([LlmToolCall("c", "echo", {"value": "x"})], requests)
    runtime = guarded_runtime(client, counts)
    [pending] = runtime.send(session, "go").pending_approvals
    session.thread().record(
        answers_in(way, *((pending.id if own == ASKED else own, yes) for own, yes in given))
    )
    runtime.send(session, "")
    runtime.send(session, "next")
    [result] = [r for row in requests[-1].messages for r in row.get("tool_results", [])]
    return counts, result["result"]


ASKED = "asked"
BLANK = [
    pytest.param("", id="empty"),
    pytest.param("   ", id="spaces"),
    pytest.param("\u200b", id="an-invisible-character"),
]
MISSING = [pytest.param(None, id="null"), pytest.param(..., id="missing")]
EACH_WAY = [
    pytest.param(way, blank.values[0], id=f"{way}-{blank.id}")
    for way in ("one-row", "two-rows", "old-row")
    for blank in (*BLANK, *(MISSING if way == "old-row" else ()))
]


@pytest.mark.parametrize("no_first", [True, False], ids=["no-then-yes", "yes-then-no"])
@pytest.mark.parametrize(("way", "blank"), EACH_WAY)
def test_a_no_that_does_not_say_what_it_is_about(way: str, blank: Any, no_first: bool) -> None:
    answers = [(blank, False), (ASKED, True)]
    counts, result = after(way, *(answers if no_first else answers[::-1]))
    assert counts == {}
    assert UNREADABLE in result


@pytest.mark.parametrize("blank", BLANK)
def test_control_a_yes_under_such_an_id_says_nothing(blank: str) -> None:
    assert after("one-row", (blank, True), (ASKED, True)) == ({"echo": 1}, "echo:x")
    assert after("two-rows", (ASKED, True), (blank, True)) == ({"echo": 1}, "echo:x")
    assert after("one-row", (blank, True)) == ({}, "No approval response provided")


@pytest.mark.parametrize("missing", [None, ..., ""], ids=["null", "missing", "empty"])
def test_a_no_to_a_call_without_an_id_as_0_1_0_stored_it(missing: Any) -> None:
    """The model still reads the person's reason. The call beside it does not run."""
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    [no] = answers_in("old-row", (missing, False))
    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": own, "name": "echo", "arguments": {"value": value}}
                    for own, value in (("", "a"), ("c2", "b"))
                ],
                "harness_tool_names": ["echo"],
            },
            {
                "type": "tool_approval_request",
                "approvals": [{"id": "", "tool": "echo"}, {"id": "c2", "tool": "echo"}],
            },
            {**no, "reason": "Too expensive."},
        ]
    )
    record_approval(session, "c2", True)
    runtime = guarded_runtime(once([], requests), counts)
    runtime.send(session, "")
    runtime.send(session, "next")

    assert counts == {}
    refused, beside = [r for row in requests[-1].messages for r in row.get("tool_results", [])]
    assert refused["result"] == "Too expensive."
    assert beside["result"].endswith("it may have run")


@pytest.mark.parametrize(
    ("at", "runs"),
    [(1, 1), (2, 0), (3, 0)],
    ids=["before-the-step", "before-the-yes", "at-the-end"],
)
def test_an_entry_that_is_no_object_stays_stored_and_is_not_sent(at: int, runs: int) -> None:
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    client = once([LlmToolCall("c", "echo", {"value": "x"})], requests)
    runtime = guarded_runtime(client, counts)
    [pending] = runtime.send(session, "go").pending_approvals
    record_approval(session, pending.id, True)
    thread = session.thread()

    def entries() -> list[Any]:
        return list((thread._store.get(thread._key) or {})["messages"])

    stored = entries()
    assert len(stored) == 3
    thread._store.put(thread._key, {"messages": [*stored[:at], "lost", *stored[at:]]})
    runtime.send(session, "")
    runtime.send(session, "next")

    assert counts.get("echo", 0) == runs
    for request in requests[1:]:
        kinds = [row["type"] for row in request.messages]
        assert kinds[:3] == ["user", "assistant", "tool_result"]
        assert set(kinds) == {"user", "assistant", "tool_result"}
        [result] = request.messages[2]["tool_results"]
        assert result["result"] == "echo:x" if runs else UNREADABLE in result["result"]
    assert len(requests) == 3
    assert entries()[at] == "lost" and entries().count("lost") == 1
    kept = [entry["position"] for entry in entries() if isinstance(entry, dict)]
    assert kept == list(range(1, len(kept) + 1))
