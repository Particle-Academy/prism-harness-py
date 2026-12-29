"""Which of the leases held in this context stand on a session.

A session is its key AND the store its lock is in: one key in two stores is two
sessions, and a turn on one of them says nothing about the other.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from prism_harness.address_index import IndexedSessionStore
from prism_harness.stores.base import SessionStore
from prism_harness.stores.file import FileSessionStore

__all__ = ["HOLDS", "Fence", "Hold", "holds_on", "same_place"]

#: Runs a write of the harness only while the lease it checks is still held, in
#: one step under the lease key's own lock. With the lease gone it raises
#: :meth:`~prism_harness.errors.HarnessError.session_lock_lost` and writes nothing.
Fence = Callable[[Callable[[], Any]], Any]


@dataclass(frozen=True)
class Hold:
    """A lease this context holds, or the live lease of another run it writes beside."""

    store: SessionStore
    key: str
    token: str | None
    #: By what is written under it: ``thread`` or ``state``.
    fences: Mapping[str, Fence] = field(default_factory=dict)
    #: Another run on the session is live, and what is written here goes beside it: a
    #: new message may record its own rows, but a write that would move the conversation
    #: past a step with an open call of that run is refused ``run_live``.
    beside: bool = False


#: Every hold of this context, the newest last.
HOLDS: ContextVar[tuple[Hold, ...]] = ContextVar("prism_harness_holds", default=())


def holds_on(store: SessionStore, key: str) -> Iterator[Hold]:
    """The holds of this context on the session ``key`` in ``store``, the newest first."""
    for hold in reversed(HOLDS.get()):
        if hold.key == key and same_place(hold.store, hold.token, store, key):
            yield hold


def same_place(held_in: SessionStore, token: str | None, store: SessionStore, key: str) -> bool:
    """Whether the lease ``token`` of the session ``key``, held in ``held_in``, is one
    in ``store`` too.

    Two objects can read one store. Where the objects do not say, the lease does: it
    is another store only if the lease is still there and cannot be seen here. With
    the lease gone that is not known, and it counts as the same store: what goes on
    under a lost lease is refused.
    """
    mine, other = _inner(held_in), _inner(store)
    if mine is other:
        return True
    if isinstance(mine, FileSessionStore) and isinstance(other, FileSessionStore):
        return mine.directory.resolve() == other.directory.resolve()
    return _holds(other, key, token) or not _holds(mine, key, token)


def _inner(store: SessionStore) -> SessionStore:
    while isinstance(store, IndexedSessionStore):
        store = store._inner
    return store


def _holds(store: SessionStore, key: str, token: str | None) -> bool:
    record = store.get(f"{key}:lease")
    return token is not None and isinstance(record, dict) and record.get("token") == token
