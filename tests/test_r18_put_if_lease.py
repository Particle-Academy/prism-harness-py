"""A fenced write lands only while the lease is still ours, checked by the
STORE in the same step as the write (``put_if_lease``).

The fence already checks the run lease under the lease key's lock just
before a write. What it cannot see is a lease taken between that check and
the store call (a lock that lapsed by its TTL, say). A store that offers
``put_if_lease`` re-checks the lease inside its own write step and writes
nothing when it is gone; the run then fails with ``session_lock_lost``.
Every built-in store offers it. A custom store without it keeps the narrower
check, with one warning.

The takeover is forced INSIDE the store call, through a hook on the store,
before the store writes: deterministic, no sleeps.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from test_run_lease_and_unsupplied_tools import _sessions

from prism_harness import FileSessionStore, HarnessError, Session
from prism_harness.thread import _record_in_run

ROW = {"type": "user", "content": "A row the lapsed run must not land."}


def _take_over_inside(store: Any, session: Session, method_names: tuple[str, ...]) -> list[str]:
    """Hook ``store``: on entry to any of ``method_names`` for a key of this
    session, another worker takes the session's run lease, then the store's
    own method runs."""
    lease_key = f"{session.key()}:lease"
    locks = session._lock_store
    seen: list[str] = []
    for name in method_names:
        real = getattr(store, name, None)
        if real is None:
            continue

        def hooked(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            key = args[0] if args else kwargs.get("key")
            # Not the lease key itself: that is the lease being taken.
            if (
                isinstance(key, str)
                and key.startswith(session.key())
                and key != lease_key
                and not seen
            ):
                seen.append(_name)
                locks.put(lease_key, {"token": "other-worker"})
            return _real(*args, **kwargs)

        setattr(store, name, hooked)
    return seen


def test_the_file_store_lands_no_thread_row_once_the_lease_is_taken_inside_its_write() -> None:
    first, open_session = _sessions()
    thread = first.thread()
    before = len(thread.messages())
    seen = _take_over_inside(thread._store, first, ("put", "put_if_lease"))

    with pytest.raises(HarnessError) as caught, first.run_lease(60):
        _record_in_run(thread, [dict(ROW)], "run-1")

    assert seen, "the takeover never fired"
    assert str(getattr(caught.value.code, "value", caught.value.code)) == "session_lock_lost"
    assert len(open_session().thread().messages()) == before


def test_the_memory_store_lands_no_state_write_once_the_lease_is_taken_inside_its_write() -> None:
    first, open_session = _sessions()
    seen = _take_over_inside(first._ephemeral, first, ("put", "put_if_lease"))

    with pytest.raises(HarnessError) as caught, first.run_lease(60):
        first.using_model("written-by-a-lapsed-run")

    assert seen, "the takeover never fired"
    assert str(getattr(caught.value.code, "value", caught.value.code)) == "session_lock_lost"
    assert open_session().model() == "m1"


def test_every_built_in_store_offers_put_if_lease() -> None:
    first, _ = _sessions()
    for store in (first._ephemeral, first._raw_durable):
        assert callable(getattr(store, "put_if_lease", None)), type(store).__name__


class _CustomStore:
    """A store with the base contract only: no ``put_if_lease``."""

    def __init__(self, inner: FileSessionStore) -> None:
        self._inner = inner

    def get(self, key: str) -> dict[str, Any] | None:
        return self._inner.get(key)

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._inner.put(key, payload, ttl_seconds)

    def forget(self, key: str) -> None:
        self._inner.forget(key)

    def with_lock(
        self, key: str, callback: Any, ttl_seconds: float = 10, wait_seconds: float = 5
    ) -> Any:
        return self._inner.with_lock(key, callback, ttl_seconds, wait_seconds)

    def durability(self) -> Any:
        return self._inner.durability()


def test_a_custom_store_without_put_if_lease_still_works_and_warns_once() -> None:
    import tempfile

    from prism_harness import MemorySessionStore, Participant, PrismHarness
    from prism_harness import thread as thread_module

    thread_module._WARNED_STORES.discard("_CustomStore")
    directory = tempfile.mkdtemp(prefix="prism-custom-store-")
    locks = MemorySessionStore()
    harness = PrismHarness(
        drivers={
            "memory": lambda: locks,
            "custom": lambda: _CustomStore(FileSessionStore(directory)),
        },
        stores={"ephemeral": "memory", "durable": "custom"},
    )
    session = harness.for_(Participant("User", 1)).session("custom")
    thread = session.thread()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with session.run_lease(60):
            _record_in_run(thread, [dict(ROW)], "run-1")
            _record_in_run(thread, [dict(ROW)], "run-1")
    assert len(thread.messages()) == 2
    mine = [w for w in caught if "put_if_lease" in str(w.message)]
    assert len(mine) == 1, [str(w.message) for w in caught]
