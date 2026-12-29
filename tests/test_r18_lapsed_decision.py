"""A decision from a holder whose lease lapsed lands nothing.

A decision is judged and written in one step under the thread's lock. One made
while holding the session's lock is fenced by that lock's lease as well: checked
again under the lease key's lock in the same step as the write. A holder whose
lease lapsed, while another worker took the session, decided and ran, writes no
decision row: it gets ``session_lock_lost``.

The lapse and the second worker's whole decision and resume are forced between
the moment the first holder takes the session and its decision.
"""

from __future__ import annotations

import tempfile
from contextvars import Context

import pytest
from test_carry_forward_0_5_x import Echo, LeaseLocks
from test_runtime import GUARDED, CountingTool, once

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
def test_writes_no_decision_for_a_holder_whose_lease_lapsed_while_another_worker_decided_and_ran(
    monkeypatch: pytest.MonkeyPatch, path: str, first: bool, second: bool
) -> None:
    clock = [0.0]
    locks = LeaseLocks(clock)
    monkeypatch.setattr(session_module, "lease_now", lambda: int(clock[0]))
    directory = tempfile.mkdtemp(prefix="prism-lapsed-decision-")

    def worker_session() -> Session:
        harness = PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        session = harness.for_(Participant("User", 1)).session("support")
        session.using_mode("guarded").using_provider("anthropic").using_model("m")
        return session

    echo = Echo()

    def runtime() -> AgentRuntime:
        return AgentRuntime(
            client=once([LlmToolCall("p", "echo", {"value": "P"})]),
            modes=GUARDED,
            tools=ToolRegistry().register(echo).register(CountingTool("shout", {})),
        )

    approval = runtime().send(worker_session(), "go").pending_approvals[0].id

    def decide(session: Session, approved: bool) -> None:
        reason = None if approved else "no"
        if path == "record_approval":
            record_approval(session, approval, approved, reason)
        else:
            runtime().decide(session, approval, approved, reason)

    fired: list[bool] = []

    def second_worker() -> None:
        other = worker_session()
        decide(other, second)
        runtime().send(other, "")
        fired.append(True)

    def held(session: Session) -> None:
        clock[0] += 1000  # the first holder's lease lapses
        Context().run(second_worker)
        decide(session, first)

    with pytest.raises(HarnessError) as caught:
        worker_session().lock(held)

    assert fired == [True]
    assert str(getattr(caught.value.code, "value", caught.value.code)) == "session_lock_lost"
    decisions = [
        response["approved"]
        for entry in worker_session().thread().messages()
        if entry.message.get("type") == "tool_result" and not entry.message.get("tool_results")
        for response in entry.message.get("tool_approval_responses") or []
    ]
    assert decisions == [second]
    assert echo.runs == (1 if second else 0)
