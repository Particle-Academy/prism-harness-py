"""The two surfaces of ``parked_elsewhere`` (G-387 round 18, A7) and the
still-pending listing (A6), at the real seam.

RAISED: a newer step found DURING the run (before its next model step, or
after a step's batch) stops the run with ``HarnessError`` coded
``run_not_permitted`` (``parked_elsewhere``). RETURNED: a newer step found only
after the run's end events (a RunFinished / ToolApprovalAsked listener, a
host) ends the turn with ``finish_reason`` and ``stopped_because``
``parked_elsewhere`` and no pending approvals. A parked turn lists a request
only while ITS OWN step is still the paused step, never by approval id alone.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_concurrent_supersede import Hooked
from test_repeated_call_ids import say
from test_review_r16_items import Both

from prism_harness import HarnessError


def newer_step(approval: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "h9", "name": "echo", "arguments": {"n": 9}}],
        "tool_approval_requests": [{"approval_id": approval, "tool_call_id": "h9"}],
    }


@pytest.mark.parametrize("shape", ["text", "structured"])
@pytest.mark.parametrize("same_id", [False, True])
def test_a_newer_step_parked_after_the_end_steps_is_returned_parked_elsewhere(
    shape: str, same_id: bool
) -> None:
    """RETURNED (A7): a newer host step with its own request is recorded
    while the parked turn runs its end steps (here the plan's after-turn
    hook, where host code runs; this port emits no RunFinished for a park).
    With ``same_id`` that request reuses the approval id this turn's step
    asked for (A6: the id alone never lists it). The turn is not awaiting
    approval, lists nothing, and ran nothing."""
    world = Hooked()
    say(world, ("c1", "echo", {"n": 1}))
    plans = world.runtime._plans
    native = plans.after_turn
    fired: list[int] = []

    def after_turn(session: Any) -> None:
        if not fired:
            fired.append(1)
            rows = world.root().thread().rows()
            asked = next(
                r["tool_approval_requests"][0]["approval_id"]
                for r in reversed(rows)
                if r.get("type") == "assistant" and r.get("tool_approval_requests")
            )
            world.root().thread().record(
                [{"type": "user", "content": "Host."}, newer_step(asked if same_id else "apr_h9")]
            )
        native(session)

    plans.after_turn = after_turn  # type: ignore[method-assign]
    if shape == "structured":
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        response: Any = world.runtime.send_structured(world.root(), "Go", schema)
    else:
        response = world.runtime.send(world.root(), "Go")

    assert fired == [1]
    assert response.pending_approvals == []
    assert response.stopped_because == response.finish_reason
    # A request that reuses an issued approval id for another call is never
    # answered by that id's decision, and its step still waits: the newer
    # step is parked either way.
    assert response.finish_reason == "parked_elsewhere"
    assert world.ran_with == []


def test_a_newer_step_found_during_the_run_is_raised_parked_elsewhere() -> None:
    """RAISED (A7): an ungated call's tool parks a newer step on the session
    while it runs; the run stops before its next model step."""
    world = Both()

    def during() -> None:
        world.root().thread().record([newer_step("apr_h9")])

    world.during = during
    say(world, ("c1", "lookup", {"n": 1}))
    with pytest.raises(HarnessError) as stopped:
        world.runtime.send(world.root(), "Go")

    assert stopped.value.code == "run_not_permitted"
    assert "parked_elsewhere" in str(stopped.value)
