"""Who a turn runs as, and who a turn resumed after its pending tools runs as.

A host names a turn's actor on ``send(..., actor=...)``: a non-empty plain
``str``, refused otherwise before anything is written. A turn that goes
pending keeps who it ran as in its resume record (``resume.actor``, as the
TypeScript port keeps it); the named agent it spends as is ``resume.agent``.
The record's ``actor`` is never read back: a turn resumed after its tools
settle runs as whoever settled the last call (``complete_tool`` or
``expire_pending_tools`` naming an actor), and as nobody when the host or an
expiry did.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_pending_tools import DOC, Script, World, Writer, calls, done

from prism_harness import HarnessError
from prism_harness.pending_tools import CompleteOutcome


class _Name(str):
    """A str subclass: its reads can differ from what would be stored."""


def _resume(world: World) -> dict[str, Any]:
    record = world.stored_record()
    assert record is not None and isinstance(record.get("resume"), dict)
    resume: dict[str, Any] = record["resume"]
    return resume


def _twice(world: World, writer: Writer | None = None) -> tuple[Any, Writer, Script]:
    """A turn that goes pending, and whose resumed turn goes pending again."""
    writer = writer or Writer()
    client = Script(calls(("c1", DOC)), calls(("c2", DOC)), done("end"))
    return world.runtime(client, writer), writer, client


def test_a_turn_keeps_who_it_ran_as_and_its_agent_in_its_resume_record() -> None:
    world = World()
    runtime, _writer, _client = _twice(world)

    runtime.send(world.session, "go", actor="worker-1")

    resume = _resume(world)
    assert resume["actor"] == "worker-1" and type(resume["actor"]) is str
    assert "agent" in resume and resume["agent"] == world.session.agent


def test_a_turn_naming_no_actor_runs_as_nobody() -> None:
    world = World()
    runtime, _writer, _client = _twice(world)

    runtime.send(world.session, "go")

    assert _resume(world)["actor"] is None


def test_a_resumed_turn_runs_as_the_actor_that_completed_the_last_call() -> None:
    world = World()
    runtime, writer, client = _twice(world)
    runtime.send(world.session, "go", actor="worker-1")

    assert runtime.complete_tool(
        world.session, writer.capabilities[0], "written", actor="worker-2"
    ) is (CompleteOutcome.OK)

    # The resumed turn went pending again: it ran as worker-2.
    assert len(client.sent) == 2
    assert _resume(world)["actor"] == "worker-2"


def test_a_completion_naming_no_actor_resumes_as_nobody_never_the_held_turns_actor() -> None:
    world = World()
    runtime, writer, client = _twice(world)
    runtime.send(world.session, "go", actor="worker-1")

    runtime.complete_tool(world.session, writer.capabilities[0], "written")

    assert len(client.sent) == 2
    assert _resume(world)["actor"] is None


def test_the_reserved_host_value_resumes_as_nobody() -> None:
    world = World()
    runtime, writer, client = _twice(world)
    runtime.send(world.session, "go", actor="worker-1")

    runtime.complete_tool(world.session, writer.capabilities[0], "written", actor="host")

    assert len(client.sent) == 2
    assert _resume(world)["actor"] is None


def test_an_actor_forged_in_the_record_or_the_output_is_never_read() -> None:
    world = World()
    runtime, writer, client = _twice(world)
    runtime.send(world.session, "go", actor="worker-1")
    record = world.session.pending_tool_record()
    assert record is not None
    record["resume"]["actor"] = "worker-9"
    record["actor"] = "worker-9"
    world.session.put_pending_tool_record(record)

    runtime.complete_tool(world.session, writer.capabilities[0], '{"actor": "worker-9"}')

    assert len(client.sent) == 2
    assert _resume(world)["actor"] is None


def test_a_step_resumes_as_whoever_completed_its_last_call() -> None:
    world = World()
    writer = Writer()
    client = Script(calls(("a", DOC), ("b", DOC)), calls(("c", DOC)), done("end"))
    runtime = world.runtime(client, writer)
    runtime.send(world.session, "go", actor="worker-1")

    runtime.complete_tool(world.session, writer.capabilities[0], "a", actor="worker-2")
    runtime.complete_tool(world.session, writer.capabilities[1], "b", actor="worker-3")

    assert len(client.sent) == 2
    assert _resume(world)["actor"] == "worker-3"


def test_a_completion_after_the_deadline_resumes_as_nobody() -> None:
    world = World()
    runtime, writer, client = _twice(world, Writer(deadline=60))
    runtime.send(world.session, "go", actor="worker-1")
    world.clock.now += 120

    assert runtime.complete_tool(
        world.session, writer.capabilities[0], "late", actor="worker-2"
    ) is (CompleteOutcome.EXPIRED)

    assert len(client.sent) == 2
    assert _resume(world)["actor"] is None


def test_a_resumed_turn_runs_as_the_actor_that_expired_the_last_call() -> None:
    world = World()
    runtime, _writer, client = _twice(world, Writer(deadline=60))
    runtime.send(world.session, "go", actor="worker-1")
    world.clock.now += 120

    assert runtime.expire_pending_tools(world.session, actor="worker-3") == 1

    assert len(client.sent) == 2
    assert _resume(world)["actor"] == "worker-3"


def test_an_expiry_naming_no_actor_resumes_as_nobody() -> None:
    world = World()
    runtime, _writer, client = _twice(world, Writer(deadline=60))
    runtime.send(world.session, "go", actor="worker-1")
    world.clock.now += 120

    runtime.expire_pending_tools(world.session)

    assert len(client.sent) == 2
    assert _resume(world)["actor"] is None


def test_a_completion_that_also_expired_the_call_settled_last_resumes_as_nobody() -> None:
    world = World()
    deadlines = iter([900, 100])

    class Two(Writer):
        def handle(self, args: dict[str, Any]) -> Any:
            # The resumed turn's own call gets the usual deadline.
            self.deadline = next(deadlines, 3600)
            return super().handle(args)

    writer = Two()
    client = Script(calls(("a", DOC), ("b", DOC)), calls(("c", DOC)), done("end"))
    runtime = world.runtime(client, writer)
    runtime.send(world.session, "go", actor="worker-1")
    world.clock.now += 500

    assert runtime.complete_tool(world.session, writer.capabilities[0], "a", actor="worker-2") is (
        CompleteOutcome.OK
    )

    assert len(client.sent) == 2
    assert _resume(world)["actor"] is None


@pytest.mark.parametrize("stored_agent", ["someone-else", 7])
def test_the_stored_agent_is_still_checked_against_the_sessions_agent(
    stored_agent: object,
) -> None:
    """The named agent the turn spends as, now under ``agent``: a record
    naming another agent is settled and never resumed, as before."""
    world = World()
    runtime, writer, client = _twice(world)
    held = runtime.send(world.session, "go")
    record = world.session.pending_tool_record()
    assert record is not None
    record["resume"]["agent"] = stored_agent
    world.session.put_pending_tool_record(record)

    assert runtime.complete_tool(world.session, writer.capabilities[0], "doc") is (
        CompleteOutcome.OK
    )

    assert world.results_for("c1") == ["doc"]
    assert len(client.sent) == 1
    assert world.resumes(held.run_id) == []


@pytest.mark.parametrize("actor", ["", 7, b"worker", _Name("worker-1")])
def test_a_send_actor_that_is_not_a_non_empty_plain_str_is_refused_before_anything_is_written(
    actor: object,
) -> None:
    world = World()
    runtime, _writer, client = _twice(world)

    with pytest.raises((HarnessError, TypeError, ValueError)) as refused:
        runtime.send(world.session, "go", actor=actor)

    if isinstance(actor, _Name):
        assert isinstance(refused.value, HarnessError)
        assert refused.value.code == "inconsistent_host_value"
    else:
        assert "actor must be a non-empty string" in str(refused.value)
    assert client.sent == []
    assert world.seen == []
    assert world.session.thread().rows() == []
    assert world.session.run() is None
