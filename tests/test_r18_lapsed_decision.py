"""A decision from a holder whose lease lapsed lands nothing.

Every path that records an approval decision records it under the session
lock, and the write is fenced by that lock's lease: checked again under the
lease key's lock in the same step as the write. A holder whose lease lapsed
after its pending check, while another worker took the session, decided
and ran, writes no decision row: it gets ``session_lock_lost``. "Denial
wins" holds only between decisions made under a valid lock or lease.

The lapse and the second worker's whole decision and resume are forced
between the first holder's pending check and its write.
"""

from __future__ import annotations

import tempfile
import threading
from typing import Any

import pytest
from test_carry_forward_0_5_x import Echo, LeaseLocks
from test_runtime import GUARDED, CountingTool, once

import prism_harness.runtime as runtime_module
import prism_harness.session as session_module
from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmToolCall,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)


@pytest.mark.parametrize("path", ["record_approval", "runtime_decide"])
@pytest.mark.parametrize(
    ("first", "second"),
    [(True, True), (True, False), (False, True)],
    ids=["approve-approve", "approve-deny", "deny-approve"],
)
def test_writes_no_decision_for_a_resumer_whose_lease_lapsed_after_its_pending_check_while_another_worker_decided_and_ran(
    monkeypatch: pytest.MonkeyPatch, path: str, first: bool, second: bool
) -> None:
    clock = [0.0]
    locks = LeaseLocks(clock)
    monkeypatch.setattr(session_module, "lease_now", lambda: int(clock[0]))
    directory = tempfile.mkdtemp(prefix="prism-lapsed-decision-")
    echo = Echo()

    def runtime() -> AgentRuntime:
        return AgentRuntime(
            client=once([LlmToolCall("p", "echo", {"value": "P"})]),
            modes=GUARDED,
            tools=ToolRegistry().register(echo).register(CountingTool("shout", {})),
        )

    def worker_session() -> Session:
        # Each worker is a process whose harness registers its runtime, the
        # one asked what the session's offer holds when a decision is
        # recorded.
        harness = PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
            runtime=runtime(),
        )
        session = harness.for_(Participant("User", 1)).session("support")
        session.using_mode("guarded").using_provider("anthropic").using_model("m")
        return session

    approval = runtime().send(worker_session(), "go").pending_approvals[0].id

    def decide(session: Session, approved: bool) -> None:
        reason = None if approved else "no"
        if path == "record_approval":
            record_approval(session, approval, approved, reason)
        else:
            runtime().decide(session, approval, approved, reason)

    original = runtime_module.pending_approval_ids  # type: ignore[attr-defined]
    holder = threading.get_ident()
    fired: list[bool] = []
    errors: list[str] = []

    def second_worker() -> None:
        try:
            other = worker_session()
            decide(other, second)
            runtime().send(other, "")
        except HarnessError as error:
            errors.append(f"second:{error.code}")

    def checked(rows: Any) -> list[str]:
        pending = original(rows)
        if threading.get_ident() == holder and not fired:
            fired.append(True)
            clock[0] += 1000  # the first holder's lease lapses
            worker = threading.Thread(target=second_worker)
            worker.start()
            worker.join(60)
        return pending

    monkeypatch.setattr(runtime_module, "pending_approval_ids", checked)

    with pytest.raises(HarnessError) as caught:
        decide(worker_session(), first)

    assert fired
    assert errors == []
    assert str(getattr(caught.value.code, "value", caught.value.code)) == "session_lock_lost"
    decisions = [
        response["approved"]
        for entry in worker_session().thread().messages()
        if entry.message.get("type") == "tool_result" and not entry.message.get("tool_results")
        for response in entry.message.get("tool_approval_responses") or []
    ]
    assert decisions == [second]
    assert echo.runs == (1 if second else 0)
