"""A no after a yes is refused only when it can stop nothing any more.

That is when every call its question could mean has started or has a result. As
long as one of them has not, the no is stored. No call runs in either case.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once, refuses_decision

from prism_harness import Session, record_approval
from prism_harness.thread import _HARNESS_RECORDING
from prism_harness.thread_rows import started_row


def a_step(calls: int, results: int, starts: int, yes: bool) -> Session:
    """A step whose calls share one id, with a result for the first ``results`` of
    them and a start for the first ``starts``."""
    session = a_session("guarded")
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "p", "name": "echo", "arguments": {"value": n}} for n in range(calls)
        ],
        "tool_approval_requests": [
            {"approval_id": "apr_0", "tool_call_id": "p", "arguments_format": 1}
        ],
        "harness_tool_names": ["echo", "shout"],
    }
    rows: list[dict[str, Any]] = [{"type": "user", "content": "go"}, step]
    position = session.thread().record(rows, "run-1", _HARNESS_RECORDING)[1].position
    if yes:
        record_approval(session, "apr_0", True)
    after = [started_row("p", "echo", f"apr_{at}", position) for at in range(starts)]
    entries = [
        {"tool_call_id": "p", "tool_name": "echo", "args": {"value": n}, "result": f"done {n}"}
        for n in range(results)
    ]
    if entries:
        after.append({"type": "tool_result", "tool_results": entries})
    if after:
        session.thread().record(after, "run-1", _HARNESS_RECORDING)
    return session


OPEN = [
    pytest.param(1, 0, 0, id="not-started"),
    pytest.param(2, 1, 0, id="the-other-call-has-a-result"),
    pytest.param(2, 0, 1, id="the-other-call-started"),
]
TOO_LATE = [
    pytest.param(1, 0, 1, id="started"),
    pytest.param(1, 1, 0, id="has-a-result"),
    pytest.param(2, 2, 0, id="both-have-a-result"),
]


def runs_nothing(session: Session) -> None:
    counts: dict[str, int] = {}
    runtime = guarded_runtime(once([]), counts)
    runtime.send(session, "")
    runtime.send(session, "next")
    assert counts == {}


@pytest.mark.parametrize(("calls", "results", "starts"), OPEN)
def test_a_no_that_can_still_stop_a_call_is_stored(calls: int, results: int, starts: int) -> None:
    session = a_step(calls, results, starts, yes=True)
    before = len(session.thread().messages())
    record_approval(session, "apr_0", False, "not now")
    assert len(session.thread().messages()) == before + 1
    runs_nothing(session)


@pytest.mark.parametrize(("calls", "results", "starts"), TOO_LATE)
def test_a_no_that_can_stop_nothing_is_refused(calls: int, results: int, starts: int) -> None:
    session = a_step(calls, results, starts, yes=True)
    refuses_decision(session, "apr_0", False)
    runs_nothing(session)


@pytest.mark.parametrize(("calls", "results", "starts"), [*OPEN, *TOO_LATE])
def test_a_no_without_a_yes_is_stored(calls: int, results: int, starts: int) -> None:
    session = a_step(calls, results, starts, yes=False)
    before = len(session.thread().messages())
    record_approval(session, "apr_0", False, "not now")
    assert len(session.thread().messages()) == before + 1
    runs_nothing(session)
