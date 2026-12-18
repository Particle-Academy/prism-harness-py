"""An approval already stored on a step that can only be denied never runs.

A decision refuses an approval of a step that can only be denied when it is
made. An approval can still be in the stored thread: it was recorded while
the step could be approved, and the step can only be denied by the time it
resumes; or a host wrote the decision row itself through ``Thread.record``.
In both cases a sibling call of the step is denied, so the resume closes the
step: the approved call gets the not-run outcome, never its handler, and the
only tool events are ToolDenied.

Entered where the real caller enters: the rows are stored first, then
``AgentRuntime.send`` resumes.
"""

from __future__ import annotations

from test_r18_legacy_deny_only import World

from prism_harness import record_approval

NOT_RUN = "Tool call was not run because its step has no offer record the harness can verify"
TOOL_EVENTS = {
    "ToolAutoAllowed",
    "ToolApprovalAsked",
    "ToolApproved",
    "ToolDenied",
    "ToolApprovalExpired",
}


def _step(world: World) -> None:
    """Two gated calls, c1 (x) and c2 (y), parked through a harness with a
    runtime: the step carries its offer record and can be approved."""
    world.session().thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "x", "arguments": {}},
                    {"id": "c2", "name": "y", "arguments": {}},
                ],
                "tool_approval_requests": [
                    {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1},
                    {"approval_id": "a2", "tool_call_id": "c2", "arguments_format": 1},
                ],
            },
        ]
    )


def _drop_offer_record(world: World) -> None:
    """The step's offer record is no longer there: it can only be denied."""
    thread = world.session().thread()
    document = world.document()
    for entry in document["messages"]:
        entry["message"].pop("harness_unsupplied", None)
    thread._store.put(thread._key, document)


def _tool_events(world: World) -> list[str]:
    return [
        type(event).__name__ for event in world.events if type(event).__name__ in TOOL_EVENTS
    ]


def _assert_closed_with_nothing_run(world: World) -> None:
    assert world.counts == {}
    assert world.outcomes() == {"c1": [NOT_RUN], "c2": ["no"]}
    assert _tool_events(world) == ["ToolDenied", "ToolDenied"]


def test_an_approval_stored_before_the_step_could_only_be_denied_never_runs() -> None:
    world = World()
    _step(world)
    record_approval(world.session(), "a1", True)
    record_approval(world.session(), "a2", False, "no")
    _drop_offer_record(world)

    world.runtime().send(world.session(), "")

    _assert_closed_with_nothing_run(world)


def test_a_host_decision_row_approving_a_step_that_can_only_be_denied_never_runs() -> None:
    world = World()
    world.park()
    world.session().thread().record(
        [
            {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [
                    {"approval_id": "a1", "approved": True, "reason": None}
                ],
            }
        ]
    )
    record_approval(world.session(), "a2", False, "no")

    world.runtime().send(world.session(), "")

    _assert_closed_with_nothing_run(world)
