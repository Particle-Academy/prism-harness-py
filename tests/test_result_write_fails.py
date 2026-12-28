"""An approved call whose result could not be recorded never runs again.

The store fails once, while the resume records the results of the approved
calls it ran. The resume fails loudly. No later resume runs the call again:
before it runs, the harness records that the call was started, and a call
recorded as started that has no result is answered "Tool call has no
stored result, it may have run" in the history sent to the model, and that
answer is never stored. Entered at the public seam; the model is
scripted.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime, once

from prism_harness import (
    FileSessionStore,
    LlmRequest,
    LlmToolCall,
    Session,
    record_approval,
)

STARTED = "Tool call has no stored result, it may have run"


def results(session: Session, value: str) -> list[str]:
    return [
        e["result"]
        for m in session.thread().messages()
        if m.message["type"] == "tool_result"
        for e in m.message["tool_results"]
        if e["args"].get("value") == value
    ]


def replayed(requests: list[LlmRequest], value: str) -> list[list[str]]:
    return [
        [
            e["result"]
            for m in request.messages
            if m["type"] == "tool_result"
            for e in m["tool_results"]
            if e["args"].get("value") == value
        ]
        for request in requests
    ]


@pytest.mark.parametrize("resumes", [1, 3])
def test_a_call_whose_result_write_failed_is_never_run_again(
    resumes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})], requests), counts)
    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)

    native = FileSessionStore.put
    failed: list[bool] = []

    def put(self: FileSessionStore, key: str, payload: dict[str, Any], *args: Any) -> None:
        if not failed and any(
            e.get("result") == "echo:P"
            for entry in payload.get("messages", [])
            for e in entry["message"].get("tool_results", [])
        ):
            failed.append(True)
            raise OSError("the store refused the write")
        native(self, key, payload, *args)

    monkeypatch.setattr(FileSessionStore, "put", put)
    with pytest.raises(OSError):
        runtime.send(session, "")
    for _ in range(resumes):
        runtime.send(session, "")

    assert failed == [True]
    assert counts == {"echo": 1}
    assert results(session, "P") == []
    assert replayed(requests[1:], "P") == [[STARTED]] * len(requests[1:])
    assert requests[1:]


def test_a_started_call_in_a_replaced_step_reads_interrupted_not_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []
    runtime = guarded_runtime(once([LlmToolCall("p", "echo", {"value": "P"})], requests), counts)
    approval = runtime.send(session, "go").pending_approvals[0].id
    record_approval(session, approval, True)
    native = FileSessionStore.put
    failed: list[bool] = []

    def put(self: FileSessionStore, key: str, payload: dict[str, Any], *args: Any) -> None:
        if not failed and any(
            e.get("result") == "echo:P"
            for entry in payload.get("messages", [])
            for e in entry["message"].get("tool_results", [])
        ):
            failed.append(True)
            raise OSError("the store refused the write")
        native(self, key, payload, *args)

    monkeypatch.setattr(FileSessionStore, "put", put)
    with pytest.raises(OSError):
        runtime.send(session, "")
    session.thread().record([{"type": "user", "content": "Hurry."}])
    runtime.send(session, "")
    runtime.send(session, "")

    assert counts == {"echo": 1}
    assert results(session, "P") == []
    assert replayed(requests[1:], "P") == [[STARTED]] * len(requests[1:])
    assert requests[1:]
