"""``run.pending_tool_settled``: one event per held call, once its step is
recorded, naming the call, how it settled and who completed it.

The event and its place among ``run.cancel_requested``, ``run.cancelled``,
``run.held_tools_cancelled``, ``run.finished`` and ``run.failed`` are the
reference's: every sequence below is the one the reference and the
TypeScript port announce for the same steps. ``completed_by`` is ``host``
here, the value both name when the completing call supplies no actor; this
port's completion takes none.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_pending_tools import (
    DOC,
    MODES,
    Script,
    World,
    Writer,
    _ended_holding,
    calls,
    done,
)
from test_pending_tools_durable_cancel import _hold_session_lock

from prism_harness import AgentRuntime, CancelOutcome, HarnessEvents, ToolRegistry
from prism_harness.pending_tools import CompleteOutcome

_ORDERED = (
    "run.cancel_requested",
    "run.cancelled",
    "run.pending_tool_settled",
    "run.held_tools_cancelled",
    "run.finished",
    "run.failed",
)


def _order(world: World, since: int = 0) -> list[str]:
    out: list[str] = []
    for event in world.seen[since:]:
        data = HarnessEvents.to_dict(event)
        kind = data["type"]
        if kind not in _ORDERED:
            continue
        if kind == "run.pending_tool_settled":
            out.append(f"settled:{data['status']}:{data['completed_by']}")
        elif kind == "run.cancel_requested":
            out.append(f"requested:{data['state']}")
        else:
            out.append(kind)
    return out


def _settled(world: World) -> list[dict[str, Any]]:
    return [
        data
        for data in (HarnessEvents.to_dict(event) for event in world.seen)
        if data["type"] == "run.pending_tool_settled"
    ]


def test_a_completed_call_is_announced_settled_before_the_turn_resumes() -> None:
    world = World()
    writer = Writer()
    client = Script(calls(("c1", DOC)), done("after"))
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "go")
    before = len(world.seen)

    assert runtime.complete_tool(world.session, writer.capabilities[0], "the doc") is (
        CompleteOutcome.OK
    )

    assert _order(world, before) == ["settled:done:host", "run.finished"]
    [event] = _settled(world)
    assert event == {
        "type": "run.pending_tool_settled",
        "session_key": world.session.key(),
        "run_id": held.run_id,
        "parent_run_id": None,
        "root_run_id": held.run_id,
        "turn_id": None,
        "tool_call_id": "c1",
        "tool_name": DOC,
        "status": "done",
        "completed_by": "host",
        "at": event["at"],
    }
    assert isinstance(event["at"], str) and event["at"]


def test_an_expired_call_is_announced_settled_as_expired() -> None:
    world = World()
    writer = Writer(deadline=60)
    runtime = world.runtime(Script(calls(("c1", DOC)), done("after")), writer)
    runtime.send(world.session, "go")
    before = len(world.seen)

    world.clock.now += 120
    assert runtime.expire_pending_tools(world.session) == 1

    assert _order(world, before) == ["settled:expired:host", "run.finished"]


def test_a_waiting_run_cancelled_announces_the_request_the_settled_calls_and_the_cancellation() -> (
    None
):
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None

    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK

    assert _order(world) == [
        "requested:awaiting_tool",
        "settled:cancelled:host",
        "run.cancelled",
    ]
    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.NOT_RUNNING
    assert len(_order(world)) == 3


def test_a_waiting_run_cancelled_while_the_session_is_busy_announces_its_calls_when_they_settle() -> (
    None
):
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None

    _acquired, let_go = _hold_session_lock(world)
    try:
        assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK
    finally:
        let_go()
    assert _order(world) == ["requested:awaiting_tool", "run.cancelled"]

    assert runtime.complete_tool(world.session, writer.capabilities[0], "late") is (
        CompleteOutcome.ALREADY_DONE
    )
    assert _order(world) == [
        "requested:awaiting_tool",
        "run.cancelled",
        "settled:cancelled:host",
    ]


def test_an_ended_runs_held_tools_cancel_closes_after_its_settled_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    before = len(world.seen)

    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK

    assert _order(world, before) == [
        "requested:ended_holding",
        "settled:cancelled:host",
        "run.held_tools_cancelled",
    ]


def test_a_run_cancelled_while_its_step_ran_announces_its_settled_calls_before_its_end() -> None:
    world = World()
    run_ids: list[str] = []

    class Stopper:
        name = "echo"

        def handle(self, args: dict[str, Any]) -> Any:
            run = world.session.run()
            assert run is not None
            run_ids.append(str(run["id"]))
            assert runtime.cancel(world.session, run_ids[0]) is CancelOutcome.OK
            return "stopped"

    writer = Writer()
    runtime = AgentRuntime(
        client=Script(calls(("c1", DOC), ("s1", "echo")), done("never")),
        modes=MODES,
        tools=ToolRegistry().register(writer).register(Stopper()),
        events=world.events,
        pending_clock=world.clock,
    )

    with pytest.raises(Exception):  # noqa: B017 - the turn ends cancelled
        runtime.send(world.session, "go")

    assert _order(world) == ["requested:running", "settled:cancelled:host", "run.cancelled"]
