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

from prism_harness import AgentRuntime, CancelOutcome, HarnessError, HarnessEvents, ToolRegistry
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


# -- who completed the call: the actor the host names --------------------------


class _Name(str):
    """A str subclass: its reads can differ from what would be stored."""


def test_a_completion_is_attributed_to_the_actor_the_host_names() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("after")), writer)
    runtime.send(world.session, "go")

    assert runtime.complete_tool(
        world.session, writer.capabilities[0], "the doc", actor="worker-2"
    ) is (CompleteOutcome.OK)

    [event] = _settled(world)
    assert event["status"] == "done" and event["completed_by"] == "worker-2"
    assert type(event["completed_by"]) is str


def test_a_completion_naming_no_actor_is_the_hosts() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC), ("c2", DOC)), done("after")), writer)
    runtime.send(world.session, "go")

    runtime.complete_tool(world.session, writer.capabilities[0], "one", actor="worker-2")
    # The call still pending keeps its own stamp: none yet.
    record = world.stored_record()
    assert record is not None
    stamps = {call.get("tool_call_id"): call.get("completed_by") for call in record["calls"]}
    assert stamps == {"c1": "worker-2", "c2": None}
    runtime.complete_tool(world.session, writer.capabilities[1], "two")

    assert [(e["tool_call_id"], e["completed_by"]) for e in _settled(world)] == [
        ("c1", "worker-2"),
        ("c2", "host"),
    ]


def test_a_completion_after_the_deadline_is_the_hosts_whoever_it_names() -> None:
    world = World()
    writer = Writer(deadline=60)
    runtime = world.runtime(Script(calls(("c1", DOC)), done("after")), writer)
    runtime.send(world.session, "go")
    world.clock.now += 120

    assert runtime.complete_tool(
        world.session, writer.capabilities[0], "late", actor="worker-2"
    ) is (CompleteOutcome.EXPIRED)

    assert [(e["status"], e["completed_by"]) for e in _settled(world)] == [("expired", "host")]


def test_an_expiry_is_attributed_to_the_actor_the_host_names() -> None:
    world = World()
    writer = Writer(deadline=60)
    runtime = world.runtime(Script(calls(("c1", DOC)), done("after")), writer)
    runtime.send(world.session, "go")
    world.clock.now += 120

    assert runtime.expire_pending_tools(world.session, actor="sweeper") == 1

    assert [(e["status"], e["completed_by"]) for e in _settled(world)] == [("expired", "sweeper")]


def test_a_call_a_cancel_settled_is_the_hosts_whoever_completes_it() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None
    _acquired, let_go = _hold_session_lock(world)
    try:
        runtime.cancel(world.session, held.run_id)
    finally:
        let_go()

    runtime.complete_tool(world.session, writer.capabilities[0], "late", actor="worker-2")

    assert _order(world) == [
        "requested:awaiting_tool",
        "run.cancelled",
        "settled:cancelled:host",
    ]


@pytest.mark.parametrize("actor", ["", None, 7, b"worker", _Name("worker-2")])
@pytest.mark.parametrize("entry", ["complete", "expire"])
def test_an_actor_that_is_not_a_non_empty_plain_str_is_refused_before_anything_is_written(
    actor: object, entry: str
) -> None:
    world = World()
    writer = Writer(deadline=60)
    runtime = world.runtime(Script(calls(("c1", DOC)), done("after")), writer)
    runtime.send(world.session, "go")
    world.clock.now += 120
    record_before = world.stored_record()
    before = len(world.seen)

    with pytest.raises((HarnessError, TypeError, ValueError)) as refused:
        if entry == "complete":
            runtime.complete_tool(world.session, writer.capabilities[0], "x", actor=actor)  # type: ignore[arg-type]
        else:
            runtime.expire_pending_tools(world.session, actor=actor)  # type: ignore[arg-type]

    if isinstance(actor, _Name):
        assert isinstance(refused.value, HarnessError)
        assert refused.value.code == "inconsistent_host_value"
    else:
        assert "completion actor" in str(refused.value)
    assert world.stored_record() == record_before
    assert world.seen[before:] == []
