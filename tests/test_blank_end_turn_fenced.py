"""A blank end_turn's run writes are fenced by the run lease.

After a blank step the run writes either a continuation row (and asks
again) or, out of continuations, its end with the ``empty`` outcome. If
another worker took the session's run lease meanwhile (it lapsed while the
step ran), the run that lost it writes neither: no continuation row lands in
the thread, no ``empty`` end is written, and the stored run is exactly what
the worker that now owns the session wrote.

Entered at ``send()``. The takeover runs from its own thread (another
worker's context) at a fixed point: as ``run.continued`` is announced, just
before the continuation is written, or as the empty outcome is decided, just
before the end is written.
"""

from __future__ import annotations

import tempfile
import threading
from collections.abc import Callable
from typing import Any

import pytest
from test_blank_end_turn import World, blank_step

from prism_harness import (
    FileSessionStore,
    HarnessError,
    HarnessEvent,
    MemorySessionStore,
    Participant,
    PrismHarness,
    RunContinued,
    Session,
    run_outcome,
)
from prism_harness.blank_turns import ROW_ORIGIN


def two_workers() -> tuple[Session, Callable[[], Session]]:
    """Two workers' views of one session, over shared stores."""
    directory = tempfile.mkdtemp(prefix="prism-harness-blank-fenced-")
    locks = MemorySessionStore()

    def open_session() -> Session:
        harness = PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        return harness.for_(Participant("Ada", 1)).session("support")

    first = open_session()
    first.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return first, open_session


def taking_over(open_session: Callable[[], Session], taken: list[dict[str, Any]]) -> None:
    """Another worker, on its own thread, takes the session's run lease and
    writes the run as its own."""

    def take_over() -> None:
        other = open_session()
        locks = other._lock_store
        lease_key = f"{other.key()}:lease"
        locks.with_lock(lease_key, lambda: locks.put(lease_key, {"token": "other-worker"}), 10, 5)
        run = other.state().get("run")
        assert isinstance(run, dict)
        owned = {**run, "status": "running", "owner": "other-worker"}
        other._update_state(lambda state: {**state, "run": owned})
        taken.append(owned)

    worker = threading.Thread(target=take_over)
    worker.start()
    worker.join(30)


def _code(error: HarnessError) -> str:
    return str(getattr(error.code, "value", error.code))


def test_a_continuation_after_a_blank_step_is_not_written_once_the_lease_is_taken() -> None:
    first, open_session = two_workers()
    taken: list[dict[str, Any]] = []
    world = World([blank_step()])

    def on_event(event: HarnessEvent) -> None:
        if isinstance(event, RunContinued) and not taken:
            taking_over(open_session, taken)

    world.bus.listen(on_event)

    with pytest.raises(HarnessError) as raised:
        world.runtime.send(first, "Weather in Paris?")

    assert taken, "the takeover never ran"
    assert _code(raised.value) == "session_lock_lost"
    rows = open_session().thread().rows()
    assert not any(row.get(ROW_ORIGIN) == "harness" for row in rows)
    assert rows[-1].get("type") == "assistant"
    assert len(world.client.requests) == 1
    assert open_session().state().get("run") == taken[0]


def test_an_empty_end_is_not_written_once_the_lease_is_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, open_session = two_workers()
    taken: list[dict[str, Any]] = []
    world = World([blank_step()], mode_config={"blank_continuations": 0})
    decide = run_outcome.legacy_finish

    def legacy_finish(finish_reason: str, empty: bool) -> str:
        if empty and not taken:
            taking_over(open_session, taken)
        return decide(finish_reason, empty)

    monkeypatch.setattr(run_outcome, "legacy_finish", legacy_finish)

    with pytest.raises(HarnessError) as raised:
        world.runtime.send(first, "Weather in Paris?")

    assert taken, "the takeover never ran"
    assert _code(raised.value) == "session_lock_lost"
    stored = open_session().state().get("run")
    assert stored == taken[0]
    assert stored.get("finish_reason") != "empty"
