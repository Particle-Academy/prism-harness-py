"""Each tool call is decided by its own approval.

A step is one assistant message with tool calls and the approval requests
issued for it. When a tool call id repeats among the step's calls, or a
``tool_call_id`` repeats among its approval requests, the step is ambiguous:
every gated call in it that has no result yet is denied and never runs,
whatever was decided, each with its own result. In a reply with more than one
call without an id nobody is asked: its gated calls do not run, and the model
reads that it can call each again. A step whose ids are all unique is decided
call by call.

Some providers reuse an id within one response, so two calls can arrive under
one id. This version refuses such a reply, so a step like that is one that version
0.5.5 stored. Every test enters at the public seam (``send``, ``record_approval``);
the model is scripted and the network is refused.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once, refuses_approval
from written_by_0_5_5 import a_step

from prism_harness import LlmRequest, LlmToolCall, Session, record_approval

REPEATED = "Tool call was not run because another call in this step has the same id"
MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


def again(tool: str) -> str:
    return (
        "Not run: this step has more than one call without an id. "
        f"Call {tool} again, in a reply of its own."
    )


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


def results_after_park(session: Session) -> list[tuple[str, str, Any]]:
    """Every stored result written after the parked step, as stored (never the
    provider view, which folds results by call id)."""
    stored = [entry.message for entry in session.thread().messages()]
    index = max(
        i for i, row in enumerate(stored) if row["type"] == "assistant" and row["tool_calls"]
    )
    return [
        (entry["tool_call_id"], entry["result"], entry["args"].get("value"))
        for row in stored[index + 1 :]
        if row["type"] == "tool_result"
        for entry in row["tool_results"]
    ]


def calls_of(*calls: tuple[str, str, str]) -> list[LlmToolCall]:
    return [LlmToolCall(call_id, name, {"value": value}) for call_id, name, value in calls]


SAME_ID = (("dup", "echo", "a"), ("dup", "echo", "b"))
EMPTY_ID = (("", "echo", "a"), ("", "echo", "b"))


@pytest.mark.parametrize(
    "decisions",
    [(False, True), (True, False), (True, True), (False, False)],
    ids=["deny1-approve2", "approve1-deny2", "approve-both", "deny-both"],
)
def test_two_gated_calls_under_one_id_never_run(decisions: tuple[bool, bool]) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([]), counts)

    approvals = a_step(session, calls_of(*SAME_ID))
    assert len(set(approvals)) == 2
    for approval, approved in zip(approvals, decisions, strict=True):
        record_approval(session, approval, approved, None if approved else "no")
    runtime.send(session, "")

    assert counts == {}
    assert results_after_park(session) == [("dup", REPEATED, "a"), ("dup", REPEATED, "b")]
    # A later decision and resume run nothing either.
    for approval, approved in zip(approvals, decisions, strict=True):
        if approved:
            record_approval(session, approval, True)
        else:
            refuses_approval(session, approval)
    runtime.send(session, "")
    assert counts == {}


def test_two_gated_calls_without_an_id_ask_nobody_and_never_run() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once(calls_of(*EMPTY_ID)), counts)

    first = runtime.send(session, "go")

    assert (first.pending_approvals, first.tool_calls, first.finish_reason) == ([], [], "stop")
    for _ in range(2):
        assert results_after_park(session) == [("", again("echo"), "a"), ("", again("echo"), "b")]
        runtime.send(session, "")
    assert counts == {}


def test_an_undecided_ambiguous_step_is_denied_with_the_same_reason() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([]), counts)

    a_step(session, calls_of(*SAME_ID))
    runtime.send(session, "")

    assert counts == {}
    assert [result for _, result, _ in results_after_park(session)] == [REPEATED, REPEATED]


def test_an_ungated_call_in_an_ambiguous_step_keeps_its_result() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([]), counts)
    calls = calls_of(("dup", "echo", "a"), ("dup", "echo", "b"), ("solo", "shout", "c"))

    for approval in a_step(session, calls):
        record_approval(session, approval, True)
    runtime.send(session, "")

    assert counts == {}
    assert set(outcomes_by_value(session)["c"]) == {"shout:c"}
    assert [r for r in results_after_park(session) if r[1] == REPEATED] == [
        ("dup", REPEATED, "a"),
        ("dup", REPEATED, "b"),
    ]


def test_an_ungated_call_sharing_the_gated_calls_id_never_lets_it_run() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once(calls_of(("", "shout", "a"), ("", "echo", "b"))), counts)

    first = runtime.send(session, "go")
    assert counts == {"shout": 1}
    for pending in first.pending_approvals:
        record_approval(session, pending.id, True)
    runtime.send(session, "")

    assert "echo" not in counts


def test_unique_ids_are_still_decided_call_by_call() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    runtime = guarded_runtime(
        once(calls_of(("a", "echo", "1"), ("b", "echo", "2"), ("c", "echo", "3"))), counts
    )

    first = runtime.send(session, "go")
    approvals = [pending.id for pending in first.pending_approvals]
    record_approval(session, approvals[0], False, "not this one")
    record_approval(session, approvals[1], True)
    runtime.send(session, "")

    assert counts == {"echo": 1}
    assert results_after_park(session) == [
        ("a", "not this one", "1"),
        ("b", "echo:2", "2"),
        ("c", "No approval response provided", "3"),
    ]


def outcomes_by_value(session: Session) -> dict[str, list[str]]:
    """Every stored result, by the call's ``value`` argument, never by call id."""
    found: dict[str, list[str]] = {}
    for entry in session.thread().messages():
        if entry.message["type"] == "tool_result":
            for result in entry.message["tool_results"]:
                found.setdefault(result["args"].get("value"), []).append(result["result"])
    return found


@pytest.mark.parametrize("gated_first", [True, False], ids=["gated-first", "ungated-first"])
def test_a_gated_call_without_an_id_beside_an_ungated_one_gets_its_own_outcome(
    gated_first: bool,
) -> None:
    # The ungated call runs and nobody is asked about the gated one. Results
    # are matched to calls by position, so each gets exactly one outcome.
    session = a_session("guarded")
    counts: dict[str, int] = {}
    calls = (("", "echo", "a"), ("", "shout", "b"))
    runtime = guarded_runtime(once(calls_of(*(calls if gated_first else calls[::-1]))), counts)

    first = runtime.send(session, "go")
    assert counts == {"shout": 1}
    assert first.pending_approvals == []
    runtime.send(session, "")
    runtime.send(session, "")

    assert counts == {"shout": 1}
    outcomes = {value: set(texts) for value, texts in outcomes_by_value(session).items()}
    assert outcomes == {"a": {again("echo")}, "b": {"shout:b"}}


def test_a_gated_call_the_application_stored_without_an_id_may_have_run() -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "", "name": "echo", "arguments": {"value": "a"}},
                    {"id": "", "name": "shout", "arguments": {"value": "b"}},
                ],
                "additional_content": {},
                "tool_approval_requests": [],
                "harness_tool_names": ["echo", "shout"],
            },
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": "",
                        "tool_name": "shout",
                        "args": {"value": "b"},
                        "result": "shout:b",
                        "tool_call_result_id": None,
                        "artifacts": [],
                    }
                ],
                "tool_approval_responses": [],
            },
        ]
    )
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([], requests), counts)

    runtime.send(session, "")
    runtime.send(session, "")

    assert counts == {}
    outcomes = {value: set(texts) for value, texts in outcomes_by_value(session).items()}
    assert outcomes == {"a": {MAY_HAVE_RUN}, "b": {"shout:b"}}
    for request in requests:
        assert {
            entry["args"]["value"]: entry["result"]
            for message in request.messages
            for entry in message.get("tool_results") or []
        } == {"a": MAY_HAVE_RUN, "b": "shout:b"}


@pytest.mark.parametrize(
    ("calls", "finished", "questions", "read"),
    [
        # A person was asked, but the application may have run its own step's calls.
        (["a"], 0, ["a"], [MAY_HAVE_RUN]),
        ([""], 0, [""], [MAY_HAVE_RUN]),
        (["a", "a"], 0, ["a", "a"], [MAY_HAVE_RUN, MAY_HAVE_RUN]),
        (["a", "a"], 1, ["a"], ["echo:0", MAY_HAVE_RUN]),
        # Fewer questions: nothing tells which call was asked about.
        (["a", "a"], 0, ["a"], [MAY_HAVE_RUN, MAY_HAVE_RUN]),
        (["a", "a", "a"], 1, ["a"], ["echo:0", MAY_HAVE_RUN, MAY_HAVE_RUN]),
        # Nobody was asked about the second call.
        (["a", "b"], 0, ["a"], [MAY_HAVE_RUN, MAY_HAVE_RUN]),
        # Several calls without an id.
        (["", ""], 0, ["", ""], [MAY_HAVE_RUN, MAY_HAVE_RUN]),
        (["", "", "a"], 0, ["", "", "a"], [MAY_HAVE_RUN, MAY_HAVE_RUN, MAY_HAVE_RUN]),
    ],
)
def test_what_the_model_reads_of_an_applications_step_the_conversation_left(
    calls: list[str], finished: int, questions: list[str], read: list[str]
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    entries = [
        {
            "tool_call_id": calls[at],
            "tool_name": "echo",
            "args": {"value": str(at)},
            "result": f"echo:{at}",
        }
        for at in range(finished)
    ]
    session.thread().record(
        [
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
                    for at, call in enumerate(questions)
                ],
                "harness_tool_names": ["echo", "shout"],
            },
            *([{"type": "tool_result", "tool_results": entries}] if entries else []),
            {"type": "user", "content": "Something else."},
        ]
    )
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([], requests), counts)

    runtime.send(session, "")
    runtime.send(session, "next")

    assert counts == {}
    for request in requests:
        found = {
            entry["args"]["value"]: entry["result"]
            for message in request.messages
            for entry in message.get("tool_results") or []
        }
        assert [found.get(str(at)) for at in range(len(calls))] == read


def told(value: str | None, call_id: str = "") -> dict[str, Any]:
    """The application's own result, with the call's arguments or without any."""
    return {
        "tool_call_id": call_id,
        "tool_name": "echo",
        "args": {} if value is None else {"value": value},
        "result": f"paid {value}",
    }


@pytest.mark.parametrize(
    ("calls", "results", "read"),
    [
        ([("", "0"), ("", "1")], [told("0")], ["paid 0", MAY_HAVE_RUN]),
        ([("", "0"), ("", "1")], [told("1")], [MAY_HAVE_RUN, "paid 1"]),
        ([("", "0"), ("", "1")], [told("1"), told("0")], ["paid 0", "paid 1"]),
        ([("", "0"), ("", "1"), ("a", "2")], [told("1")], [MAY_HAVE_RUN, "paid 1", MAY_HAVE_RUN]),
        # The same call twice: the result is shown once.
        ([("", "0"), ("", "0")], [told("0")], ["paid 0", MAY_HAVE_RUN]),
        # Nothing tells which call it is for: it is shown for none.
        ([("", "0"), ("", "1")], [told(None)], [MAY_HAVE_RUN, MAY_HAVE_RUN]),
        ([("", "0"), ("", "1")], [told("2")], [MAY_HAVE_RUN, MAY_HAVE_RUN]),
    ],
    ids=["first", "second", "both", "beside-an-id", "same-call-twice", "no-arguments", "others"],
)
def test_a_result_the_application_records_later_is_read_for_its_own_call_only(
    calls: list[tuple[str, str]], results: list[dict[str, Any]], read: list[str]
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": call, "name": "echo", "arguments": {"value": value}}
                    for call, value in calls
                ],
                "tool_approval_requests": [
                    {"approval_id": f"apr_{at}", "tool_call_id": call, "arguments_format": 1}
                    for at, (call, _) in enumerate(calls)
                ],
                "harness_tool_names": ["echo", "shout"],
            },
            {"type": "user", "content": "Something else."},
        ]
    )
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([], requests), counts)
    runtime.send(session, "")
    before = [text for texts in outcomes_by_value(session).values() for text in texts]
    assert before == [MAY_HAVE_RUN] * len(calls)

    session.thread().record([{"type": "tool_result", "tool_results": results}])
    runtime.send(session, "next")
    runtime.send(session, "more")

    assert counts == {}
    for request in requests[1:]:
        [step] = [at for at, m in enumerate(request.messages) if m.get("tool_calls")]
        ids = [call["id"] for call in request.messages[step]["tool_calls"]]
        assert len(set(ids)) == len(ids)
        entries = request.messages[step + 1]["tool_results"]
        assert [(e["tool_call_id"], e["result"]) for e in entries] == list(
            zip(ids, read, strict=True)
        )
        assert sum(len(m.get("tool_results") or []) for m in request.messages) == len(ids)


@pytest.mark.parametrize("name", ["echo", "", "renamed"], ids=["named", "nameless", "other-name"])
def test_a_result_stored_without_the_calls_tool_name_still_ends_the_call(name: str) -> None:
    # Pairing by position must never read a finished call as unanswered: a
    # result whose tool name is missing or different still ends the call with
    # its id, and the approved call does not run again.
    session = a_session("guarded")
    counts: dict[str, int] = {}
    session.thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "echo", "arguments": {"value": "x"}}],
                "additional_content": {},
            },
            {
                "type": "tool_approval_request",
                "approvals": [{"id": "c1", "tool": "echo", "arguments": {"value": "x"}}],
            },
            {"type": "tool_approval_response", "approval_id": "c1", "approved": True},
            {"type": "tool_result", "tool_call_id": "c1", "name": name, "result": "echo:x"},
        ]
    )

    requests: list[LlmRequest] = []
    guarded_runtime(once([], requests), counts).send(session, "")

    assert counts == {}
    assert len(requests) == 1
