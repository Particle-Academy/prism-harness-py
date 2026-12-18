"""A tool that outlasts its turn honours the durable cancel.

One cancel: ``Session.cancel`` / ``AgentRuntime.cancel``, the durable,
cross-process flag. A run waiting on tools that outlast its turn is cancelled
through it, from this process or another one; a run whose cancel landed while
its step ran ends cancelled once it holds its calls; and a waiting run whose
flag is set never has a call settle as a success afterwards, whichever of a
completion, an expiry or a new request reaches it first. Nothing of a
cancelled run is written after the cancel except the cancel's own settle.

Every write such a run makes is fenced by the session's lease: once another
worker has taken the session, the pending-call record, the held step, the
held-cancel mark and the run's own state are never written by the worker that
lost it. Each case is checked on what is STORED, read from the store itself.

Entered where a host enters: ``runtime.send``, ``runtime.cancel`` /
``session.cancel``, ``runtime.complete_tool``, ``expire_pending_tools``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from test_pending_tools import (
    DOC,
    MODES,
    Echo,
    Script,
    World,
    Writer,
    _held_cancel_runs,
    calls,
    done,
)

from prism_harness import (
    AgentRuntime,
    CancelOutcome,
    FileSessionStore,
    HarnessError,
    HarnessEvents,
    Participant,
    PrismHarness,
    Session,
    StoreTaskSource,
    ToolRegistry,
)
from prism_harness.events import RunAwaitingTool, RunCancelled, RunCancelRequested
from prism_harness.pending_tools import CompleteOutcome

INTERRUPTED = "Tool call was interrupted, it may have run"
REFUSAL = "Not run: the run was cancelled."


def _code(error: BaseException | None) -> str | None:
    if not isinstance(error, HarnessError):
        return None
    return str(getattr(error.code, "value", error.code))


def _elsewhere(world: World) -> Session:
    """The same session as another process opens it: its own harness and
    store instances over the same directory, nothing cached."""
    directory = world.directory
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    return session


def _in_another_thread(work: Callable[[], None]) -> None:
    """``work`` from its own thread: another process's context (no lease,
    no lock this thread holds)."""
    failure: list[BaseException] = []

    def run() -> None:
        try:
            work()
        except BaseException as error:  # noqa: BLE001 - re-raised below
            failure.append(error)

    other = threading.Thread(target=run)
    other.start()
    other.join(30)
    if failure:
        raise failure[0]


def _stored_run(world: World) -> dict[str, Any] | None:
    """The run slot as STORED, read from the store itself: no cancel reading
    and no held-cancel reading applied."""
    state = FileSessionStore(world.directory).get(f"{world.session.key()}:ephemeral")
    run = state.get("run") if isinstance(state, dict) else None
    return run if isinstance(run, dict) else None


def _stored_status(world: World) -> object:
    run = _stored_run(world)
    return None if run is None else run.get("status")


def _cancelled_events(world: World, run_id: str) -> int:
    return sum(
        1 for event in world.seen if isinstance(event, RunCancelled) and event.run_id == run_id
    )


def _hold_session_lock(world: World) -> tuple[threading.Event, Callable[[], None]]:
    """Another request holds the session lock until released."""
    acquired, release = threading.Event(), threading.Event()

    def hold(_live: Session) -> None:
        acquired.set()
        assert release.wait(timeout=20)

    holder = threading.Thread(target=lambda: _elsewhere(world).lock(hold, 30, 0))
    holder.start()
    assert acquired.wait(timeout=20)

    def let_go() -> None:
        release.set()
        holder.join(timeout=20)

    return acquired, let_go


# -- one cancel: a waiting run ----------------------------------------------------


def test_a_waiting_run_is_cancelled_from_another_process_and_never_resumes() -> None:
    world = World()
    writer = Writer()
    client = Script(calls(("c1", DOC), ("c2", DOC)), done("never"))
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None and _stored_status(world) == "awaiting_tool"

    # Another process, with no runtime of its own: the flag is durable, and
    # the waiting run is settled as soon as its session is free.
    assert _elsewhere(world).cancel(held.run_id) is CancelOutcome.OK

    for capability in writer.capabilities:
        assert runtime.complete_tool(world.session, capability, "the doc") is (
            CompleteOutcome.ALREADY_DONE
        )
    assert world.results_for("c1") == [INTERRUPTED]
    assert world.results_for("c2") == [INTERRUPTED]
    assert _stored_status(world) == "cancelled"
    assert _cancelled_events(world, held.run_id) == 1
    assert len(client.sent) == 1
    assert world.resumes(held.run_id) == []
    assert world.session.pending_tools() == []
    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.NOT_RUNNING
    assert _cancelled_events(world, held.run_id) == 1


@pytest.mark.parametrize("reached_by", ["complete", "expire", "new message"])
def test_a_waiting_run_whose_cancel_could_not_settle_never_settles_a_call_as_done(
    reached_by: str,
) -> None:
    """The session was busy when the cancel landed: the flag is written and
    the settle is left to whoever reaches the run next. That settle cancels
    the calls; none of them reads as the job's output, and nothing resumes."""
    world = World()
    writer = Writer(deadline=60)
    client = Script(calls(("c1", DOC)), done("never"), done("the next turn"))
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None

    _acquired, let_go = _hold_session_lock(world)
    try:
        assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK
    finally:
        let_go()
    assert _stored_status(world) == "awaiting_tool"
    # The cancel announced the run's one run.cancelled itself, as every port
    # does; the settle that ends it later announces nothing more.
    assert _cancelled_events(world, held.run_id) == 1

    if reached_by == "complete":
        outcome = runtime.complete_tool(world.session, writer.capabilities[0], "the doc")
        assert outcome is CompleteOutcome.ALREADY_DONE
    elif reached_by == "expire":
        world.clock.now += 120
        runtime.expire_pending_tools(world.session)
    else:
        runtime.send(world.session, "something else")

    assert world.results_for("c1") == [INTERRUPTED]
    assert _cancelled_events(world, held.run_id) == 1
    assert world.resumes(held.run_id) == [] or reached_by == "new message"
    if reached_by != "new message":
        assert _stored_status(world) == "cancelled"
        assert len(client.sent) == 1
    # Never a second announcement, whatever reaches it later.
    runtime.complete_tool(world.session, writer.capabilities[0], "late")
    runtime.expire_pending_tools(world.session)
    assert _cancelled_events(world, held.run_id) == 1


def test_a_cancel_landing_after_the_job_started_ends_the_run_cancelled_once_it_holds() -> None:
    """The cancel lands from another process while the step runs, after the
    job started: the run never parks. Its call settles as interrupted (the
    job started, it may have run) and the run ends cancelled, announced
    once."""
    world = World()
    run_ids: list[str] = []

    def cancel_elsewhere(_capability: str) -> None:
        run = _elsewhere(world).run()
        assert run is not None
        run_ids.append(str(run["id"]))
        _in_another_thread(lambda: _expect_ok(_elsewhere(world).cancel(run_ids[0])))

    writer = Writer(on_start=cancel_elsewhere)
    client = Script(calls(("c1", DOC)), done("never"))
    runtime = world.runtime(client, writer)

    with pytest.raises(HarnessError) as stopped:
        runtime.send(world.session, "go")

    assert _code(stopped.value) == "run_cancelled"
    assert world.of(RunAwaitingTool) == []
    assert world.results_for("c1") == [INTERRUPTED]
    assert _stored_status(world) == "cancelled"
    assert _cancelled_events(world, run_ids[0]) == 1
    assert world.session.pending_tools() == []
    assert runtime.complete_tool(world.session, writer.capabilities[0], "late") is (
        CompleteOutcome.ALREADY_DONE
    )
    assert "late" not in str(world.session.thread().rows())
    assert len(client.sent) == 1


def test_a_cancel_landing_before_the_pending_open_starts_no_job() -> None:
    """The cancel lands from another process inside the tool's own handler:
    the pending open reads the durable flag and starts nothing."""
    world = World()

    class CancelsElsewhereThenPends(Writer):
        def handle(self, args: dict[str, Any]) -> Any:
            run = _elsewhere(world).run()
            assert run is not None
            _in_another_thread(lambda: _expect_ok(_elsewhere(world).cancel(str(run["id"]))))
            return super().handle(args)

    writer = CancelsElsewhereThenPends()
    client = Script(calls(("c1", DOC)), done("never"))
    runtime = AgentRuntime(
        client=client,
        modes=MODES,
        tools=ToolRegistry().register(writer).register(Echo()),
        events=world.events,
        pending_clock=world.clock,
    )

    with pytest.raises(HarnessError) as stopped:
        runtime.send(world.session, "go")

    assert _code(stopped.value) == "run_cancelled"
    assert writer.capabilities == []
    assert world.results_for("c1") == [REFUSAL]
    assert world.stored_record() is None
    assert _stored_status(world) == "cancelled"
    assert world.of(RunAwaitingTool) == []


def _expect_ok(outcome: CancelOutcome) -> None:
    assert outcome is CancelOutcome.OK


def test_a_waiting_run_cancelled_twice_is_cancelled_once() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None

    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK
    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.NOT_RUNNING
    assert _elsewhere(world).cancel(held.run_id) is CancelOutcome.NOT_RUNNING

    assert [
        (HarnessEvents.to_dict(event)["type"], HarnessEvents.to_dict(event).get("state"))
        for event in world.seen
        if isinstance(event, (RunCancelRequested, RunCancelled))
    ] == [("run.cancel_requested", "awaiting_tool"), ("run.cancelled", None)]
    assert _stored_status(world) == "cancelled"


# -- fenced: a run that lost its session writes none of this ----------------------


def _take_over(world: World, taken: list[dict[str, Any]]) -> None:
    """Another worker takes the session's lease and writes the run as its
    own, from its own thread (its own context)."""

    def take() -> None:
        other = _elsewhere(world)
        locks = other._lock_store
        lease_key = f"{other.key()}:lease"
        locks.with_lock(lease_key, lambda: locks.put(lease_key, {"token": "other-worker"}), 10, 5)
        run = other.state().get("run")
        assert isinstance(run, dict)
        owned = {**run, "status": "running", "owner": "other-worker"}
        other._update_state(lambda state: {**state, "run": owned})
        taken.append(owned)

    _in_another_thread(take)


def test_the_pending_record_is_never_written_once_the_lease_is_lost() -> None:
    world = World()
    taken: list[dict[str, Any]] = []

    class LosesTheSession(Writer):
        def handle(self, args: dict[str, Any]) -> Any:
            _take_over(world, taken)
            return super().handle(args)

    writer = LosesTheSession()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)

    with pytest.raises(HarnessError) as lost:
        runtime.send(world.session, "go")

    assert _code(lost.value) == "session_lock_lost"
    assert taken, "the takeover never ran"
    assert world.stored_record() is None
    assert writer.capabilities == []
    assert _stored_run(world) == taken[0]


def test_the_held_step_is_never_written_once_the_lease_is_lost() -> None:
    world = World()
    taken: list[dict[str, Any]] = []
    writer = Writer(on_start=lambda _capability: _take_over(world, taken))
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)

    with pytest.raises(HarnessError) as lost:
        runtime.send(world.session, "go")

    assert _code(lost.value) == "session_lock_lost"
    assert taken, "the takeover never ran"
    stored = world.stored_record()
    # What the open wrote before the session was lost, and nothing after:
    # no held step, no call parked as pending.
    assert stored is None or not stored.get("held")
    assert stored is None or all(call.get("status") != "pending" for call in stored["calls"])
    assert _stored_run(world) == taken[0]
    assert world.of(RunAwaitingTool) == []


def test_the_awaiting_status_is_never_written_once_the_lease_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    taken: list[dict[str, Any]] = []
    original = StoreTaskSource.hold_claimed

    def lose_then_hold(self: StoreTaskSource, *args: Any, **kwargs: Any) -> Any:
        _take_over(world, taken)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StoreTaskSource, "hold_claimed", lose_then_hold)
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), Writer())

    with pytest.raises(HarnessError) as lost:
        runtime.send(world.session, "go")

    assert _code(lost.value) == "session_lock_lost"
    assert taken, "the takeover never ran"
    assert _stored_run(world) == taken[0]
    assert world.of(RunAwaitingTool) == []


def test_a_failed_run_is_never_written_once_the_lease_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    taken: list[dict[str, Any]] = []

    def lose_then_fail(*_args: Any, **_kwargs: Any) -> Any:
        _take_over(world, taken)
        raise RuntimeError("the task store is down")

    monkeypatch.setattr(StoreTaskSource, "hold_claimed", lose_then_fail)
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), Writer())

    with pytest.raises((HarnessError, RuntimeError)):
        runtime.send(world.session, "go")

    assert taken, "the takeover never ran"
    assert _stored_run(world) == taken[0]


def test_the_held_cancel_mark_is_never_written_once_the_lease_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_pending_tools import _ended_holding

    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    taken: list[dict[str, Any]] = []
    original = Session.mark_held_cancelled

    def lose_then_mark(self: Session, run_id: str) -> Session:
        _take_over(world, taken)
        return original(self, run_id)

    monkeypatch.setattr(Session, "mark_held_cancelled", lose_then_mark)

    with pytest.raises(HarnessError) as lost:
        runtime.cancel(world.session, held_run)

    assert _code(lost.value) == "session_lock_lost"
    assert taken, "the takeover never ran"
    assert _held_cancel_runs(world) == {}
    store = FileSessionStore(world.directory)
    assert store.get(f"{world.session.key()}:held-cancel:{held_run}") is None
    assert _stored_run(world) == taken[0]
