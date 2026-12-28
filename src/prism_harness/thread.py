"""The stored conversation a session is bound to."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from prism_harness.errors import HarnessError
from prism_harness.stores.base import SessionStore
from prism_harness.thread_rows import UNREADABLE_ENTRY, rows_under_own_ids

__all__ = ["Thread", "ThreadMessage"]


class _HarnessRecording:
    def __repr__(self) -> str:
        return "<the harness's own recording path>"


#: The harness's own recording path, internal to this package.
#: Rows recorded with it, and only those, are stored as the harness's: their
#: marks (the step a result row answers) are honoured, and a row they hold
#: never counts as recorded from outside a run. A row a host records through
#: :meth:`Thread.record` is always read as written from outside.
_HARNESS_RECORDING = _HarnessRecording()


@dataclass(frozen=True)
class ThreadMessage:
    #: Position in the conversation, from 1. Assigned by the thread, never by
    #: the caller.
    position: int
    #: The serialised message -- whatever ``prism-ai-core``'s ``message_from_dict``
    #: can rebuild.
    message: dict[str, Any]
    #: The run that produced it, when there was one.
    run_id: str | None
    recorded_at: str
    #: True when the harness itself recorded it, inside its run, never for a
    #: row recorded through the public :meth:`Thread.record` alone.
    harness: bool = False
    #: ``"decision"`` for a decision :func:`~prism_harness.record_approval`
    #: took, ``"application"`` for a row recorded through :meth:`Thread.record`,
    #: None for the harness's own rows and for rows of earlier versions.
    recorded_as: str | None = None


class Thread:
    """DURABLE by construction: it lives in the durable slot, so it is the one
    thing here a flushed cache cannot take away. The PHP reference keeps it as
    Eloquent rows for the same reason.

    **Position is assigned inside a lock.** :meth:`record` takes the lock before
    reading the current length. Two turns landing concurrently would otherwise
    both read position 4 and both write position 5, and the conversation would
    silently lose a message -- the race the reference tracks as
    prism-harness#2. Doing the read and the write inside one lock is the fix,
    not a retry afterwards.
    """

    def __init__(self, store: SessionStore, key: str) -> None:
        self._store = store
        self._key = key

    def exists(self) -> bool:
        """Read only: no allocation, lock or empty transcript write."""
        return self._store.get(self._key) is not None

    def messages(self) -> list[ThreadMessage]:
        stored = self._store.get(self._key)
        if stored is None:
            return []

        entries = stored.get("messages")
        if not isinstance(entries, list):
            return []

        return [self._to_message(entry) for entry in entries]

    def _entries(self) -> list[ThreadMessage]:
        """The rows as this package reads them, each result under its call's own id."""
        return self._read(self.messages())

    @staticmethod
    def _read(entries: list[ThreadMessage]) -> list[ThreadMessage]:
        return [
            entry if row is entry.message else replace(entry, message=row)
            for entry, row in zip(entries, rows_under_own_ids(entries), strict=True)
        ]

    def count(self) -> int:
        return len(self.messages())

    def record(
        self,
        messages: Sequence[dict[str, Any]],
        run_id: str | None = None,
        origin: object = None,
    ) -> list[ThreadMessage]:
        """Append messages, in order, and return them with their positions.

        Read-and-write inside ONE lock. See the class docstring.

        Whoever can write an assistant message with tool calls and approval
        requests decides what a later approval runs. Never build such a message
        from client input or from an imported transcript.

        ``origin`` is internal to the harness; a host never passes it.
        """
        kind = {"harness": True} if origin is _HARNESS_RECORDING else {"recorded_as": "application"}
        if not messages:
            return []

        return self._append(lambda _: messages, run_id, kind)

    def _record_decision(
        self,
        message: Callable[[list[ThreadMessage]], dict[str, Any] | None],
        run_id: str | None,
    ) -> None:
        """Append the decision ``message`` makes of the stored rows, or nothing.

        Internal to the harness. The rows are read under the lock the decision
        is written under, so what is refused is judged on what is stored.
        """

        def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
            decision = message(entries)
            return [] if decision is None else [decision]

        self._append(rows, run_id, {"recorded_as": "decision"})

    def _record_start(
        self,
        message: Callable[[list[ThreadMessage]], dict[str, Any] | None],
        run_id: str | None,
    ) -> bool:
        """Append the started row ``message`` makes of the stored rows, or
        nothing, and say whether it was written.

        Internal to the harness. The rows are read under the lock the row is
        written under, so a call starts only while the stored rows say it may.
        """

        def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
            start = message(entries)
            return [] if start is None else [start]

        return self._append(rows, run_id, {"harness": True}) != []

    def _append(
        self,
        rows: Callable[[list[ThreadMessage]], Sequence[dict[str, Any]]],
        run_id: str | None,
        kind: dict[str, Any],
    ) -> list[ThreadMessage]:
        def append() -> list[ThreadMessage]:
            stored = self._store.get(self._key) or {}
            existing = stored.get("messages")
            existing = existing if isinstance(existing, list) else []
            messages = rows(self._read([self._to_message(entry) for entry in existing]))
            if not messages:
                return []
            recorded_at = datetime.now(timezone.utc).isoformat()
            # An entry that is no object has no position, and is kept as it is.
            last = sum(isinstance(entry, dict) for entry in existing)

            appended = [
                {
                    "position": last + index + 1,
                    "message": message,
                    "run_id": run_id,
                    "recorded_at": recorded_at,
                    **kind,
                }
                for index, message in enumerate(messages)
            ]

            self._store.put(self._key, {**stored, "messages": [*existing, *appended]})

            return [self._to_message(entry) for entry in appended]

        return self._store.with_lock(self._key, append)

    def clear(self) -> None:
        """Forget the conversation.

        Deliberately separate from :meth:`Session.forget`, which drops only the
        ephemeral half. Losing a thread is not a cache miss and must never be a
        side effect of clearing session state.
        """

        def empty() -> None:
            stored = self._store.get(self._key) or {}
            self._store.put(self._key, {**stored, "messages": []})

        self._store.with_lock(self._key, empty)

    @staticmethod
    def _to_message(entry: Any) -> ThreadMessage:
        if not isinstance(entry, dict):
            return ThreadMessage(0, {"type": UNREADABLE_ENTRY}, None, "")
        message = entry.get("message")

        if not isinstance(message, dict):
            raise HarnessError.unmappable_content(
                f"a stored thread entry has no message object (position {entry.get('position')})"
            )

        position = entry.get("position")
        run_id = entry.get("run_id")
        recorded_at = entry.get("recorded_at")
        recorded_as = entry.get("recorded_as")

        return ThreadMessage(
            position=position if isinstance(position, int) else 0,
            message=message,
            run_id=run_id if isinstance(run_id, str) else None,
            recorded_at=recorded_at if isinstance(recorded_at, str) else "",
            harness=entry.get("harness") is True,
            recorded_as=recorded_as if isinstance(recorded_as, str) else None,
        )
