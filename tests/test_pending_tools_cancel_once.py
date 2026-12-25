"""A waiting run is cancelled at most once.

A run waiting on tools that outlast its turn is cancelled once: ``run.cancelled``
is announced exactly once however many instances or workers cancel it, settle
it or complete its calls at the same moment. The section that settles its held
calls, writes its end and decides who announces it takes the session's cancel
lock ONCE, inside the session lock, and is not re-entrant. Another holder of
that lock (a second instance, another process) makes it WAIT, and then it sees
what the first did; held past the wait, it is REFUSED (``session_locked``) and
writes nothing, so whoever reaches the run next finishes it, still once. The
held calls are settled before the end is written, in that one section: no
reader ever finds the run ended with its calls still unsettled.

Every case enters where a host enters, from instances of their own over one
directory, and is checked on what is stored.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from test_pending_tools import DOC, Script, World, Writer, calls, done
from test_pending_tools_durable_cancel import (
    INTERRUPTED,
    _cancelled_events,
    _elsewhere,
    _hold_session_lock,
    _stored_status,
)

from prism_harness import CancelOutcome, FileSessionStore, HarnessError
from prism_harness.pending_tools import CompleteOutcome
from prism_harness.stores.file import FileSessionStore as Files


def _waiting(world: World) -> tuple[Any, Writer, str]:
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)
    held = runtime.send(world.session, "go")
    assert held.run_id is not None and _stored_status(world) == "awaiting_tool"
    return runtime, writer, held.run_id


def _hold_cancel_lock(world: World, seconds: float) -> threading.Thread:
    """Another instance (a store of its own over the directory) holds the
    session's cancel lock for ``seconds``."""
    acquired = threading.Event()
    key = f"{world.session.key()}:cancel-lock"

    def hold() -> None:
        def inside() -> None:
            acquired.set()
            time.sleep(seconds)

        FileSessionStore(world.directory).with_lock(key, inside, seconds + 30, 0)

    holder = threading.Thread(target=hold)
    holder.start()
    assert acquired.wait(timeout=20)
    return holder


def _flagged_but_unsettled(world: World, runtime: Any, run_id: str) -> None:
    """The cancel landed while another request held the session: the flag
    stands, the run still waits on its calls."""
    _acquired, let_go = _hold_session_lock(world)
    try:
        assert runtime.cancel(world.session, run_id) is CancelOutcome.OK
    finally:
        let_go()
    assert _stored_status(world) == "awaiting_tool"


def test_two_instances_cancelling_at_once_announce_the_run_cancelled_once() -> None:
    world = World()
    _runtime, _writer, run_id = _waiting(world)
    runtimes = [world.runtime(Script(done()), Writer()) for _ in range(2)]
    sessions = [_elsewhere(world) for _ in range(2)]
    gate = threading.Barrier(2, timeout=20)
    outcomes: list[str] = []

    def cancel(index: int) -> None:
        gate.wait()
        outcomes.append(runtimes[index].cancel(sessions[index], run_id).value)

    threads = [threading.Thread(target=cancel, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    assert sorted(outcomes) == ["not-running", "ok"]
    assert _cancelled_events(world, run_id) == 1
    assert _stored_status(world) == "cancelled"
    assert world.results_for("c1") == [INTERRUPTED]


def test_a_cancel_waits_for_a_cancel_lock_another_instance_holds_then_ends_the_run_once() -> None:
    world = World()
    runtime, _writer, run_id = _waiting(world)

    holder = _hold_cancel_lock(world, 1.5)
    started = time.monotonic()
    try:
        assert runtime.cancel(world.session, run_id) is CancelOutcome.OK
    finally:
        holder.join(30)

    assert time.monotonic() - started > 0.9
    assert _stored_status(world) == "cancelled"
    assert _cancelled_events(world, run_id) == 1
    assert world.results_for("c1") == [INTERRUPTED]
    # The other instance, once it has the lock, sees it done.
    assert _elsewhere(world).cancel(run_id) is CancelOutcome.NOT_RUNNING
    assert _cancelled_events(world, run_id) == 1


def test_a_completion_waits_for_a_cancel_lock_another_instance_holds_then_ends_the_run_once() -> (
    None
):
    world = World()
    runtime, writer, run_id = _waiting(world)
    _flagged_but_unsettled(world, runtime, run_id)

    holder = _hold_cancel_lock(world, 1.5)
    started = time.monotonic()
    try:
        outcome = runtime.complete_tool(world.session, writer.capabilities[0], "the doc")
    finally:
        holder.join(30)

    assert outcome is CompleteOutcome.ALREADY_DONE
    assert time.monotonic() - started > 0.9
    assert _stored_status(world) == "cancelled"
    assert _cancelled_events(world, run_id) == 1
    assert world.results_for("c1") == [INTERRUPTED]


def test_a_cancel_refused_by_a_cancel_lock_another_instance_holds_writes_nothing() -> None:
    world = World()
    runtime, writer, run_id = _waiting(world)
    record_before = world.stored_record()
    before = len(world.seen)

    holder = _hold_cancel_lock(world, 12)
    refused = None
    try:
        runtime.cancel(world.session, run_id)
    except HarnessError as error:
        refused = error
    finally:
        holder.join(40)

    assert refused is not None and refused.code == "session_locked"
    assert world.seen[before:] == []
    assert _stored_status(world) == "awaiting_tool"
    assert world.stored_record() == record_before
    assert Files(world.directory).get(f"{world.session.key()}:cancel") is None
    assert world.results_for("c1") == []

    # Nothing was written: cancelling again ends it, announced once.
    assert runtime.cancel(world.session, run_id) is CancelOutcome.OK
    assert _cancelled_events(world, run_id) == 1
    assert runtime.complete_tool(world.session, writer.capabilities[0], "late") is (
        CompleteOutcome.ALREADY_DONE
    )
    assert _cancelled_events(world, run_id) == 1


def test_a_settle_refused_by_a_cancel_lock_another_instance_holds_writes_nothing() -> None:
    """The flag stands; the completion that would settle the run cannot take
    the cancel lock. It writes NOTHING: no call settled, no held step
    recorded, no end, no announcement. The next to reach the run finishes it,
    once."""
    world = World()
    runtime, writer, run_id = _waiting(world)
    _flagged_but_unsettled(world, runtime, run_id)
    record_before = world.stored_record()
    before = len(world.seen)

    holder = _hold_cancel_lock(world, 12)
    refused = None
    try:
        runtime.complete_tool(world.session, writer.capabilities[0], "the doc")
    except HarnessError as error:
        refused = error
    finally:
        holder.join(40)

    assert refused is not None and refused.code == "session_locked"
    assert world.seen[before:] == []
    assert _stored_status(world) == "awaiting_tool"
    assert world.stored_record() == record_before
    assert world.results_for("c1") == []

    assert runtime.complete_tool(world.session, writer.capabilities[0], "the doc") is (
        CompleteOutcome.ALREADY_DONE
    )
    assert world.results_for("c1") == [INTERRUPTED]
    assert _stored_status(world) == "cancelled"
    assert _cancelled_events(world, run_id) == 1
    runtime.expire_pending_tools(world.session)
    assert runtime.cancel(world.session, run_id) is CancelOutcome.NOT_RUNNING
    assert _cancelled_events(world, run_id) == 1


def test_no_reader_finds_the_run_ended_before_its_calls_are_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the moment the run's end is stored, its held calls are already
    settled and its held step recorded."""
    world = World()
    runtime, _writer, run_id = _waiting(world)
    seen_at_end: list[tuple[object, list[str]]] = []
    real = FileSessionStore.put

    def put(
        store: FileSessionStore,
        key: str,
        payload: dict[str, Any],
        ttl_seconds: float | None = None,
    ) -> None:
        run = payload.get("run") if key.endswith(":ephemeral") else None
        if isinstance(run, dict) and run.get("status") == "cancelled" and not seen_at_end:
            record = FileSessionStore(world.directory).get(f"{world.session.key()}:pending-tools")
            seen_at_end.append(
                (None if record is None else bool(record.get("held")), world.results_for("c1"))
            )
        real(store, key, payload, ttl_seconds)

    monkeypatch.setattr(FileSessionStore, "put", put)
    assert runtime.cancel(world.session, run_id) is CancelOutcome.OK
    monkeypatch.undo()

    assert seen_at_end == [(False, [INTERRUPTED])]
    assert _cancelled_events(world, run_id) == 1


# -- the same announcements as every other port -----------------------------------

#: The run events a cancel of a waiting run announces, in the order the
#: reference and the TypeScript port announce them.
_CANCEL_EVENTS = ("run.cancel_requested", "run.cancelled", "run.finished", "run.failed")


def _run_events(world: World, run_id: str, since: int = 0) -> list[str]:
    return [
        event.type
        for event in world.seen[since:]
        if getattr(event, "type", None) in _CANCEL_EVENTS
        and getattr(event, "run_id", None) == run_id
    ]


def test_a_waiting_run_cancelled_directly_is_announced_requested_then_cancelled() -> None:
    world = World()
    runtime, writer, run_id = _waiting(world)
    before = len(world.seen)

    assert runtime.cancel(world.session, run_id) is CancelOutcome.OK
    assert _run_events(world, run_id, before) == ["run.cancel_requested", "run.cancelled"]

    # Whatever settles it afterwards announces nothing more.
    runtime.complete_tool(world.session, writer.capabilities[0], "The report.")
    runtime.expire_pending_tools(world.session)
    assert runtime.cancel(world.session, run_id) is CancelOutcome.NOT_RUNNING
    assert _stored_status(world) == "cancelled"
    assert _run_events(world, run_id, before) == ["run.cancel_requested", "run.cancelled"]


def test_a_waiting_run_cancelled_directly_while_its_session_is_busy_is_announced_at_the_cancel() -> (
    None
):
    """The cancel cannot settle the calls (another request holds the
    session): its run.cancelled is announced at the cancel all the same, as
    the reference does, and the settle that ends the run later announces no
    second one."""
    world = World()
    runtime, writer, run_id = _waiting(world)
    before = len(world.seen)

    _flagged_but_unsettled(world, runtime, run_id)
    assert _run_events(world, run_id, before) == ["run.cancel_requested", "run.cancelled"]

    runtime.complete_tool(world.session, writer.capabilities[0], "The report.")
    runtime.complete_tool(world.session, writer.capabilities[0], "Again.")
    assert _stored_status(world) == "cancelled"
    assert world.results_for("c1") == [INTERRUPTED]
    assert _run_events(world, run_id, before) == ["run.cancel_requested", "run.cancelled"]


def test_a_waiting_runs_one_announcement_is_claimed_in_the_session_durable_store() -> None:
    """``<sessionKey>:cancel-announced`` = ``{"runs": {"<runId>": "<iso8601>"}}``,
    beside the cancel flags, the record every port keeps."""
    world = World()
    runtime, _writer, run_id = _waiting(world)

    _flagged_but_unsettled(world, runtime, run_id)

    record = Files(world.directory).get(f"{world.session.key()}:cancel-announced")
    assert isinstance(record, dict) and list(record) == ["runs"]
    assert list(record["runs"]) == [run_id]
    assert isinstance(record["runs"][run_id], str)
