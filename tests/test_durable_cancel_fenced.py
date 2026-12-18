"""A cancel's run writes are fenced by the run lease, as every run write is.

The run lease (``<sessionKey>:lease``) decides which worker owns a session.
Once another worker has taken it (the turn's lease lapsed while a call ran),
the turn that lost it writes nothing more to the session: not its run's
start (its run history and tags included), and not its end, whether that end
is the cancel ending the run as it stopped, or a cancel that landed during
the last step turning a completed run cancelled. Each such write fails
``session_lock_lost`` and the stored run is exactly what the worker that now
owns the session wrote.

The worker runs through ``AgentRuntime.send``; the takeover is forced just
as the run's end is written (when the worker takes the cancel lock it writes
the end under), from another thread, so the interleaving is fixed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import pytest
from test_durable_cancel import EndingStore, World
from test_r18_g472 import _sessions

from prism_harness import HarnessError

T = TypeVar("T")


def _code(error: BaseException | None) -> str | None:
    if not isinstance(error, HarnessError):
        return None
    return str(getattr(error.code, "value", error.code))


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    yield made
    made.close()


def _take_over_at_the_end(world: World, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """When the worker takes its cancel lock to write the run's end, another
    worker (its own thread, so its own context) first takes the session's
    run lease and writes the run as its own."""
    taken: list[dict[str, Any]] = []
    real = EndingStore.with_lock

    def take_over() -> None:
        other = world.web_session()
        locks = other._lock_store
        lease_key = f"{other.key()}:lease"
        locks.with_lock(lease_key, lambda: locks.put(lease_key, {"token": "other-worker"}), 10, 5)
        run = other.state().get("run")
        assert isinstance(run, dict)
        owned = {**run, "status": "running", "owner": "other-worker"}
        other._update_state(lambda state: {**state, "run": owned})
        taken.append(owned)

    def with_lock(
        store: EndingStore,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        if key.endswith(":cancel-lock") and not taken:
            worker = threading.Thread(target=take_over)
            worker.start()
            worker.join(30)
        return real(store, key, callback, ttl_seconds, wait_seconds)

    monkeypatch.setattr(EndingStore, "with_lock", with_lock)
    return taken


def _cancel_elsewhere(world: World, outcome: list[str]) -> None:
    """The web process cancels the worker's current run, from its own thread."""

    def cancel() -> None:
        outcome.append(world.cancel(world.run_id()))

    thread = threading.Thread(target=cancel)
    thread.start()
    thread.join(30)


def test_a_cancel_ending_a_stopped_run_writes_nothing_once_its_lease_is_taken(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome: list[str] = []
    world.during["search"] = lambda: _cancel_elsewhere(world, outcome)
    world.calls(("search", {"query": "tigers"}), ("weather", {"city": "Detroit"}))
    taken = _take_over_at_the_end(world, monkeypatch)

    error = world.turn("send")

    assert outcome == ["ok"]
    assert taken, "the takeover never fired"
    assert world.ran == {"search": 1, "weather": 0}
    assert _code(error) == "run_cancelled"
    # The run is exactly what the worker that took the session wrote: the
    # cancelled end of the run that lost it was not written.
    assert world.web_session().state().get("run") == taken[0]
    assert "run.cancelled" not in world.names()


def test_a_cancel_landing_in_the_last_step_writes_no_end_once_the_lease_is_taken(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome: list[str] = []
    world.on_request = lambda _count: _cancel_elsewhere(world, outcome)
    world.text("All done.")
    taken = _take_over_at_the_end(world, monkeypatch)

    error = world.turn("send")

    assert outcome == ["ok"]
    assert taken, "the takeover never fired"
    assert _code(error) == "session_lock_lost"
    assert world.web_session().state().get("run") == taken[0]
    assert "run.cancelled" not in world.names()


def test_beginning_a_run_writes_no_run_or_run_history_once_the_lease_is_taken() -> None:
    first, open_session = _sessions()
    before = open_session().state()
    lease_key = f"{first.key()}:lease"
    locks = first._lock_store

    code = None
    with first.run_lease(60):
        locks.with_lock(lease_key, lambda: locks.put(lease_key, {"token": "other-worker"}), 10, 5)
        try:
            first.begin_run(
                "11111111-1111-4111-8111-111111111111",
                "guarded",
                "anthropic",
                "m1",
                parent_run_id="22222222-2222-4222-8222-222222222222",
            )
        except HarnessError as error:
            code = _code(error)

    assert code == "session_lock_lost"
    stored = open_session().state()
    assert stored == before
    assert "run" not in stored
    assert "run_history" not in stored
