"""A plan and an answer to a call that a later row of the application replaced.

Such an answer starts nothing, so the plan does not go on as if the call had been
carried out: the step reads that its approval was withdrawn, from the moment the
row is stored. What ran is read first.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_calls_of_a_cancelled_plan import Trip, outcomes
from test_plan_budget import pending, steps

from prism_harness import record_approval

REPLACED = "Tool call was not run because a later step replaced it"


def the_plan(trip: Trip) -> Any:
    return trip.runtime.plan(trip.session).current()


def a_row_of_the_application(trip: Trip) -> None:
    trip.session.thread().record([{"type": "user", "content": "Something else."}])


@pytest.mark.parametrize("yes", ["before-the-row", "after-the-row"])
def test_a_step_does_not_go_on_with_a_yes_to_a_replaced_call(yes: str) -> None:
    trip = Trip()
    approval = trip.asks(2)

    if yes == "before-the-row":
        record_approval(trip.session, approval, True)
    a_row_of_the_application(trip)
    if yes == "after-the-row":
        trip.runtime.decide(trip.session, approval, True)
    # No reply is queued: another model step would raise.
    outcome = trip.advance()

    assert trip.ran == []
    assert outcome.status == "not_active"
    plan = the_plan(trip)
    assert (plan.status, plan.blocked_reason) == ("blocked", "approval_withdrawn")
    assert plan.steps()[0]["state"] == "failed"
    assert trip.goes_on()[-1] == REPLACED
    assert trip.ran == []
    assert outcomes(trip.session) == [REPLACED]
    assert the_plan(trip).status == "blocked"


def test_a_step_does_not_go_on_once_the_replaced_call_has_its_outcome() -> None:
    trip = Trip()
    record_approval(trip.session, trip.asks(2), True)
    a_row_of_the_application(trip)
    # The next message stores the call's outcome before the plan is read.
    assert trip.goes_on()[-1] == REPLACED
    assert outcomes(trip.session) == [REPLACED]

    trip.advance()

    assert trip.ran == []
    assert outcomes(trip.session) == [REPLACED]
    plan = the_plan(trip)
    assert (plan.status, plan.blocked_reason) == ("blocked", "approval_withdrawn")


def test_a_persons_step_is_not_done_by_a_yes_to_a_replaced_question() -> None:
    trip = Trip()
    trip.active(2)
    trip.calls(("plan_pause_for_person", {"kind": "approve", "question": "May I book it?"}))
    trip.advance()
    [approval] = pending(trip)

    record_approval(trip.session, approval, True)
    a_row_of_the_application(trip)
    trip.advance()

    assert trip.ran == []
    plan = the_plan(trip)
    assert (plan.status, plan.blocked_reason) == ("blocked", "approval_withdrawn")
    [asked] = [step for step in plan.steps() if step["owner"] == "human"]
    assert asked["state"] == "failed"


def test_a_plan_is_not_waiting_for_a_draft_that_was_replaced() -> None:
    trip = Trip()
    trip.calls(("plan_draft", {"goal": "Plan the trip", "steps": steps(2)}))
    trip.runtime.send(trip.session, "Plan the trip")
    [approval] = pending(trip)

    record_approval(trip.session, approval, True)
    a_row_of_the_application(trip)
    trip.advance()

    assert trip.ran == []
    assert the_plan(trip).status == "rejected"


def test_a_step_goes_on_with_a_yes_to_a_call_that_ran_before_the_row() -> None:
    trip = Trip()
    record_approval(trip.session, trip.asks(2), True)
    trip.goes_on()
    a_row_of_the_application(trip)

    trip.text("Step done.")
    trip.advance()

    assert trip.ran == ["weather"]
    assert the_plan(trip).blocked_reason != "approval_withdrawn"
