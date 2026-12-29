"""A newer step waiting on a DECIDED approval still waits (G-387 round 18,
A17 and A18; the Lane C review of main).

A run reads "is another step waiting?" in three places: before each model
step (the nested-park stop), after a batch of calls, and once the turn's end
steps ran (decision 8). Each must count every UNRESOLVED approval: those still
pending AND those decided but not yet acted on. Reading only the pending ones
made a person's approval look like nothing was waiting: the turn reported
``replaced`` while an approved call waited (A17), or the run took another
model step past the newer step and replaced it, voiding the approval (A18).

Entered at the real seam: ``AgentRuntime.send`` with a host recording a step
and a person approving it while the run's own ungated call runs.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from test_repeated_call_ids_in_a_step import say
from test_review_r16_items import Both, misplaced

from prism_harness import HarnessError, record_approval
from prism_harness.resume_rows import placed_view

REPLACED = "Tool call was not run because a later step replaced it"


def _host_step() -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "h9", "name": "echo", "arguments": {"n": 9}}],
        "tool_approval_requests": [{"approval_id": "apr_h9", "tool_call_id": "h9"}],
    }


def _host_records(world: Both, rows: list[dict[str, Any]]) -> None:
    """A host records ``rows`` on the root session (the during-run hook)."""
    world.root().thread().record(rows)


def _record_and_approve(world: Both) -> None:
    world.root().thread().record([_host_step()])
    record_approval(world.root(), "apr_h9", True)


def _outcome(world: Both) -> str:
    try:
        return world.runtime.send(world.root(), "Go").finish_reason
    except HarnessError as error:
        # RAISED during the run (run_not_permitted, its text naming it).
        return "parked_elsewhere" if "(parked_elsewhere)" in str(error) else str(error)


def _h9_outcomes(world: Both) -> list[str]:
    return [
        entry["result"]
        for row in world.fresh().root().thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry.get("tool_call_id") == "h9"
    ]


def test_a_turn_whose_step_a_newer_approved_step_replaced_is_parked_elsewhere() -> None:
    """A17: the turn's own step parks on c1 while its ungated c2 runs; a host
    records a newer gated step and a person approves it. The turn is NOT
    "replaced" (an approved call waits): it is parked elsewhere, and the next
    empty send runs the approved call once."""
    world = Both()
    world.during = lambda: _record_and_approve(world)
    say(world, ("c1", "echo", {"n": 1}), ("c2", "lookup", {"n": 2}))

    assert _outcome(world) == "parked_elsewhere"

    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    assert world.ran_with == [("lookup", {"n": 2}), ("echo", {"n": 9})]
    for request in world.requests:
        assert misplaced(list(request.messages)) == []


def test_an_ungated_step_never_answers_past_a_newer_approved_step() -> None:
    """A18: an ungated-only step; while its call runs a host records a gated
    step and a person approves it. The nested-park stop counts the decided
    approval: the run stops before another model step, the newer step is not
    replaced, and the person's approval is acted on by the next send."""
    world = Both()
    world.during = lambda: _record_and_approve(world)
    say(world, ("c2", "lookup", {"n": 2}))
    world.text("Done.")
    asked = len(world.requests)

    assert _outcome(world) == "parked_elsewhere"
    assert len(world.requests) - asked == 1  # the step itself, never a second
    assert REPLACED not in _h9_outcomes(world)

    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    assert ("echo", {"n": 9}) in world.ran_with
    assert _h9_outcomes(world) == ["echo:9"]
    assert misplaced(placed_view(world.fresh().root().thread().rows())) == []


@pytest.mark.parametrize("decision", [True, False])
def test_a_decision_on_the_turns_own_step_keeps_it_awaiting_approval(decision: bool) -> None:
    """Decision 8 as amended, both ways (A14): while the run's own step is
    still the paused one, a decision recorded meanwhile leaves the turn
    awaiting approval; the next resume records exactly one outcome for the
    call (it runs once when approved, one denial when denied)."""
    world = Both()

    def during() -> None:
        rows = world.root().thread().rows()
        approval = next(
            request["approval_id"]
            for row in rows
            if row.get("type") == "assistant"
            for request in row.get("tool_approval_requests", [])
        )
        record_approval(world.root(), approval, decision, None if decision else "no")

    world.during = during
    say(world, ("c1", "echo", {"n": 1}), ("c2", "lookup", {"n": 2}))
    response = world.runtime.send(world.root(), "Go")
    # A20: still awaiting approval with nothing left to decide, and SAYS so
    # (the reference's decidedAwaitingResume): a resume with an empty prompt
    # acts on the decision.
    assert response.finish_reason == "awaiting_approval"
    assert response.pending_approvals == []
    assert response.decided_awaiting_resume is True

    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    results = [
        entry["result"]
        for row in world.fresh().root().thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry.get("tool_call_id") == "c1"
    ]
    assert len(results) == 1
    assert (("echo", {"n": 1}) in world.ran_with) is decision
    for request in world.requests:
        assert misplaced(list(request.messages)) == []


@pytest.mark.parametrize("gated_too", [False, True])
def test_a_host_step_written_mid_turn_never_takes_the_runs_own_step_identity(
    gated_too: bool,
) -> None:
    """A16 (the TS Lane C probe P2, ported): while the run's ungated call
    runs, a host records a step with an UNGATED call and no request. The
    run's NEXT step is recorded after the replaced denial that host step is
    given, and the run knows its own step by the row it wrote (the last of
    its write), never the denial: its ungated call runs once, its gated call
    (when there is one) parks listed, and every request is valid."""
    world = Both()
    world.during = lambda: _host_records(
        world,
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "h1", "name": "lookup", "arguments": {"n": 50}}],
                "additional_content": {},
                "tool_approval_requests": [],
            }
        ],
    )
    say(world, ("u1", "lookup", {"n": 1}))
    if gated_too:
        say(world, ("u2", "lookup", {"n": 2}), ("c3", "echo", {"n": 3}))
    else:
        say(world, ("u2", "lookup", {"n": 2}))
    world.text("Outer done.")

    outcome = _outcome(world)

    assert world.ran_with == [("lookup", {"n": 1}), ("lookup", {"n": 2})]
    if gated_too:
        assert outcome == "awaiting_approval"
    else:
        assert outcome == "stop"
    for request in world.requests:
        assert misplaced(list(request.messages)) == []
    replayed = placed_view(world.fresh().root().thread().rows())
    if not gated_too:  # a parked step's undecided call has no answer yet
        assert misplaced(replayed) == []
    u2 = [
        entry["result"]
        for row in replayed
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry.get("tool_call_id") == "u2"
    ]
    assert u2 == ["lookup:2"]


def test_a_call_answered_while_an_earlier_call_of_its_batch_runs_never_runs() -> None:
    """A19 (the Lane C probe P5): two ungated calls; while the first runs, a
    host records a result for the SECOND. Each call is checked to be still
    open right before it runs, so the second never runs: the recorded result
    is its one outcome, both for the readers and for what is sent, and no
    call ever has an outcome while it is running."""
    world = Both()
    world.during = lambda: _host_records(
        world,
        [
            {
                "type": "tool_result",
                "tool_results": [
                    {
                        "tool_call_id": "c3",
                        "tool_name": "lookup",
                        "args": {"n": 3},
                        "result": "FAKE",
                    }
                ],
                "tool_approval_responses": [],
            }
        ],
    )
    say(world, ("c2", "lookup", {"n": 2}), ("c3", "lookup", {"n": 3}))
    world.text("Done.")
    world.runtime.send(world.root(), "Go")

    assert world.ran_with == [("lookup", {"n": 2})]
    sent = [
        entry["result"]
        for message in world.requests[-1].messages
        if message.get("type") == "tool_result"
        for entry in message["tool_results"]
        if entry.get("tool_call_id") == "c3"
    ]
    assert sent == ["FAKE"]
    stored = [
        entry["result"]
        for row in world.fresh().root().thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry.get("tool_call_id") == "c3"
    ]
    assert stored == ["FAKE"]
    for request in world.requests:
        assert misplaced(list(request.messages)) == []


def test_a_parked_turn_with_undecided_approvals_is_not_decided_awaiting_resume() -> None:
    """A20: an ordinary park lists its approvals and is not
    ``decided_awaiting_resume``; a turn that did not park never is."""
    world = Both()
    say(world, ("c1", "echo", {"n": 1}))
    parked = world.runtime.send(world.root(), "Go")
    assert parked.finish_reason == "awaiting_approval"
    assert [p.tool_call_id for p in parked.pending_approvals] == ["c1"]
    assert parked.decided_awaiting_resume is False
    record_approval(world.root(), parked.pending_approvals[0].id, True)
    world.text("Done.")
    done = world.fresh().runtime.send(world.root(), "")
    assert done.decided_awaiting_resume is False


def test_a_concurrent_resume_during_a_live_batch_writes_nothing() -> None:
    """A10 (coordinator ruling: the run lease): while the live run's ungated
    call runs (its step also parked a gated call), a resume on ANOTHER
    worker finds the run's unexpired run lease and is refused ``run_live``
    having written NOTHING; the live call's own result stands, its one
    outcome, and the live turn still parks on its gated call."""
    from test_concurrent_supersede import other_worker

    world = Both()
    seen: dict[str, Any] = {}

    def resume_elsewhere() -> None:
        before = len(world.root().thread().messages())
        other = other_worker(world)
        other.text("Elsewhere.")
        try:
            other.runtime.send(other.root(), "")
            seen["resume"] = "ran"
        except HarnessError as error:
            seen["resume"] = getattr(error.code, "value", error.code)
        seen["written"] = len(world.root().thread().messages()) - before

    def during() -> None:
        # Another worker: its own OS thread, so its own context (never the
        # live turn's; a tool's own nested send shares the turn's lease).
        worker = threading.Thread(target=resume_elsewhere)
        worker.start()
        worker.join(60)

    world.during = during
    say(world, ("c1", "echo", {"n": 1}), ("c2", "lookup", {"n": 2}))
    response = world.runtime.send(world.root(), "Go")

    assert seen["resume"] == "run_live", seen
    assert seen["written"] == 0
    assert response.finish_reason == "awaiting_approval"
    c2 = [
        entry["result"]
        for row in world.fresh().root().thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry.get("tool_call_id") == "c2"
    ]
    assert c2 == ["lookup:2"]
