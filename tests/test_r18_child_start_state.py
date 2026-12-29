"""A runner start and its undo change the session's mode from what is
STORED at their write, under the state lock, never from a read taken before
it (the PHP reference's review R1 fix).

- Undoing a failed child start keeps a mode another worker set after the
  start: the undo checks the slot is still its own inside the write.
- A start's provisional mode is written from the state stored at the
  start's write: a mode another worker sets meanwhile is never lost.

The other worker's write is forced between the start's (or undo's) read of
the session state and its write, through a hook on the state store.
"""

from __future__ import annotations

import threading
from typing import Any

from test_r18_g472 import _sessions

from prism_harness.session import _MODE_PRIOR, _MODE_PROVISIONAL


def _start(session: Any, run_id: str) -> dict[str, Any]:
    handle: dict[str, Any] = session.start_child(
        run_id,
        now=0,
        hold_ttl=60,
        steps=1,
        binding={},
        depth=1,
        ceiling=None,
        refs={"tree": None, "plan_ledger": None},
        mode="plan",
    )
    return handle


def _between_read_and_write(session: Any, other_write: Any) -> list[threading.Thread]:
    """Hook the session's state store: the first read of its state key runs
    ``other_write`` on another worker's thread, then the read returns what it
    read before (so the caller writes from a stale read unless it re-reads
    under the lock)."""
    store = session._ephemeral
    key = session._ephemeral_key()
    real_get = store.get
    fired: list[threading.Thread] = []

    def get(asked: str) -> Any:
        found = real_get(asked)
        if asked == key and not fired:
            worker = threading.Thread(target=other_write)
            fired.append(worker)
            worker.start()
            worker.join(0.5)  # it lands now unless the caller holds the lock
        return found

    store.get = get
    return fired


def _landed(fired: list[threading.Thread]) -> None:
    """The other worker's write is done: it may have waited for the lock."""
    [worker] = fired
    worker.join(10)
    assert not worker.is_alive()


def test_undoing_a_failed_start_keeps_a_mode_another_worker_set() -> None:
    first, open_session = _sessions()
    handle = _start(first, "run-1")
    fired = _between_read_and_write(first, lambda: open_session().using_mode("other-mode"))
    first.undo_child_start("run-1", handle)
    assert fired, "the interleaving never fired"
    _landed(fired)
    state = open_session().state()
    assert state.get("mode") == "other-mode"


def test_a_provisional_mode_takes_its_prior_from_the_state_it_changes() -> None:
    first, open_session = _sessions()
    fired = _between_read_and_write(first, lambda: open_session().using_mode("chat"))
    _start(first, "run-1")
    assert fired, "the interleaving never fired"
    _landed(fired)
    state = open_session().state()
    # The other worker's mode is never lost: under the state lock it lands
    # after the start's provisional write (a host's mode write confirms, so
    # the provisional marks go with it); from a stale read the start would
    # have written its mode, and a prior, over it.
    assert state.get("mode") == "chat"
    assert _MODE_PROVISIONAL not in state and _MODE_PRIOR not in state
