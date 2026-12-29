"""The stored conversation a session is bound to."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Protocol

from prism_harness.errors import HarnessError
from prism_harness.leases import HOLDS, Fence
from prism_harness.plain import host_row, stored_form, stored_ids_exact
from prism_harness.resume_rows import (
    CALL_BINDING,
    COPIED_ROW,
    HARNESS,
    UNSUPPLIED_AT_PARK,
    as_ran,
    bound_step,
    is_tool_step,
    requests_with_calls,
    step_calls,
    without_calls_asked_again,
    without_copied_calls,
)
from prism_harness.stores.base import SessionStore
from prism_harness.thread_rows import (
    ANSWERS_STEP,
    REPLACED_STEP,
    SUPERSEDING,
    UNREADABLE_ENTRY,
    approved_call_started,
    last_step_superseded,
    open_calls,
    rows_under_own_ids,
    step_position,
)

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

#: While a fence runs its write: whether the lease it checked is STILL ours.
#: A store offering ``put_if_lease`` checks this again in the same step as
#: its write, which closes the window between the fence's check and the store
#: call (a lock that lapsed by its TTL meanwhile, say).
_WRITE_LEASE: ContextVar[Callable[[], bool] | None] = ContextVar("_WRITE_LEASE", default=None)

#: The store types already warned about lacking ``put_if_lease``: once each.
_WARNED_STORES: set[str] = set()


def _under_lease(still_ours: Callable[[], bool], write: Callable[[], Any]) -> Any:
    """Run a fence's ``write`` with ``still_ours`` as the lease every fenced
    store write in it re-checks."""
    token = _WRITE_LEASE.set(still_ours)
    try:
        return write()
    finally:
        _WRITE_LEASE.reset(token)


def _warn_unconditional(store: object) -> None:
    name = type(store).__name__
    if name in _WARNED_STORES:
        return
    _WARNED_STORES.add(name)
    warnings.warn(
        f"prism-harness: the session store {name} has no put_if_lease, so a write "
        "made under a run lease is checked against the lease just before the "
        "store call rather than inside it. Implement put_if_lease to close that "
        "window (see the README, 'Custom session stores').",
        RuntimeWarning,
        stacklevel=3,
    )


def _put_fenced(
    store: SessionStore, key: str, payload: dict[str, Any], ttl_seconds: float | None = None
) -> None:
    """``store.put``, conditioned on the lease of the fence running it (if
    any): through the store's ``put_if_lease`` when it has one, where a lost
    lease writes nothing and raises ``session_lock_lost``; otherwise a plain
    put after the fence's own check, with a one-time warning."""
    lease = _WRITE_LEASE.get()
    if lease is None:
        store.put(key, payload, ttl_seconds)
        return
    conditional = getattr(store, "put_if_lease", None)
    if not callable(conditional):
        _warn_unconditional(store)
        store.put(key, payload, ttl_seconds)
        return
    if not conditional(key, payload, lease, ttl_seconds):
        raise HarnessError.session_lock_lost()


#: The flag on a stored thread ENTRY (beside ``run_id``, never inside the
#: message) saying the harness itself wrote the row, through its private
#: in-run write (G-406, G-387 round 15). Only such a row's marks are
#: honoured (:data:`~prism_harness.thread_rows.ANSWERS_STEP`), and nothing a
#: caller records can set it.
WRITTEN_BY_HARNESS = "harness"

#: How a row is stored: the harness's own, a decision
#: :func:`~prism_harness.record_approval` took, or one an application recorded.
_Kind = dict[str, Any]
_BY_HARNESS: _Kind = {WRITTEN_BY_HARNESS: True}
_AS_DECISION: _Kind = {"recorded_as": "decision"}
_BY_APPLICATION: _Kind = {"recorded_as": "application"}

#: What a guarded write's guard is handed (the thread's rows, as read, and
#: each row's stored position) and returns: the rows to write, or None to
#: write nothing.
Guard = Callable[[list[dict[str, Any]], list[int]], Sequence[dict[str, Any]] | None]


def _record_in_run(
    thread: Thread,
    messages: Sequence[dict[str, Any]],
    run_id: str,
    guard: Guard | None = None,
) -> list[ThreadMessage]:
    """Record ``messages`` as the runtime's own rows of run ``run_id``.

    Internal, and scoped to exactly this one record call (G-406): inside-ness
    travels as an argument of this write, never as ambient state that a host
    write made during it (from a store, a listener) could share. Each row is
    stored as written by the harness, so its marks are honoured.

    With ``guard``, the rows written are not ``messages`` but what ``guard``
    returns when handed the thread's rows (as :meth:`Thread.rows` reads them)
    INSIDE this write's lock, and nothing is written when it returns None: a
    check and the write it allows are one step, so no row recorded in between
    is missed (G-387 round 15).

    FENCED (G-387 round 18, A1/G-414): written while the run holds its
    session's lock (:meth:`~prism_harness.session.Session.lock`), the write
    first proves, inside the same write, that the lease it took is still the
    session's; when another worker has taken the session since (the lease
    lapsed while a call ran), NOTHING is written and
    :meth:`~prism_harness.errors.HarnessError.session_lock_lost` is raised."""
    if guard is None:
        return thread._append(messages, run_id, _BY_HARNESS)
    allows = guard

    def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
        allowed = allows(*_as_read(entries))
        return [] if allowed is None else list(allowed)

    return thread._append(rows, run_id, _BY_HARNESS)


@dataclass(frozen=True)
class ThreadMessage:
    #: Position in the conversation, from 1. Assigned by the thread, never by
    #: the caller.
    position: int
    #: The serialised message -- whatever ``prism-ai-core``'s ``message_from_dict``
    #: can rebuild.
    message: dict[str, Any]
    #: The run that produced it, when there was one. Says who wrote the row,
    #: never whether its marks count: see :attr:`harness`.
    run_id: str | None
    recorded_at: str
    #: True when the harness itself recorded it, inside its run: the only rows
    #: whose harness marks count. Never for a row recorded through the public
    #: :meth:`Thread.record` alone.
    harness: bool = False
    #: ``"decision"`` for a decision :func:`~prism_harness.record_approval`
    #: took, ``"application"`` for a row recorded through :meth:`Thread.record`,
    #: None for the harness's own rows and for rows of earlier versions.
    recorded_as: str | None = None

    @property
    def written_by_harness(self) -> bool:
        """The same as :attr:`harness`."""
        return self.harness


def _parks(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` (JSON-shaped) is a step that asks a person about a
    call, by the readers' own rule: a step (:func:`is_tool_step`) with at
    least one approval request object."""
    return is_tool_step(row) and bool(
        [r for r in row.get("tool_approval_requests") or [] if isinstance(r, dict)]
    )


def _with_offer(
    row: dict[str, Any], read: Mapping[str, Any], offered: Callable[[], frozenset[str]] | None
) -> dict[str, Any]:
    """``row`` as stored, judged on ``read``, the row as every reader will
    take it (its copied calls dropped): a step that parks carries the calls
    of the step AS READ whose tool the offer does not hold, each by its id
    and the approval asked for it. A step recorded where there is no offer to
    ask carries no such key: what was supplied then is not known, and its
    calls are read as those of a step an earlier version stored. Any other row
    carries no such key either. The offer
    is asked here, under the write's lock."""
    if not _parks(read):
        if UNSUPPLIED_AT_PARK in row:
            return {key: value for key, value in row.items() if key != UNSUPPLIED_AT_PARK}
        return row
    if offered is None:
        # No runtime to ask: what was supplied is not known.
        return {key: value for key, value in row.items() if key != UNSUPPLIED_AT_PARK}
    held = offered()
    # The tool names the row records it offered (the runtime's own park):
    # a call outside them is unsupplied too, so the record never contradicts
    # them (a resume refuses a record that does).
    names = row.get("harness_tool_names")
    if isinstance(names, list):
        held = held & frozenset(name for name in names if isinstance(name, str))
    asked: dict[int, str] = {
        index: request["approval_id"]
        for request, index in requests_with_calls(read)
        if index is not None and isinstance(request.get("approval_id"), str)
    }
    unsupplied = [
        {"tool_call_id": call.get("id"), "approval_id": asked.get(index)}
        for index, call in enumerate(step_calls(read))
        if call.get("name") not in held
    ]
    return {**row, UNSUPPLIED_AT_PARK: unsupplied}


class Holder(Protocol):
    """What a thread asks the session that hands it out: the leases held on it."""

    def _fence(self, what: str) -> Fence | None: ...

    def _beside_a_live_run(self) -> bool: ...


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

    def __init__(
        self,
        store: SessionStore,
        key: str,
        offer_probe: Callable[[], frozenset[str]] | None = None,
        held_by: Holder | None = None,
    ) -> None:
        self._store = store
        self._key = key
        # What the session's offer holds now (G-387 round 18, G-493): asked
        # by a write that parks a step. Set by the session that hands the
        # thread out, when a runtime serves it.
        self._offer_probe = offer_probe
        # The session that hands the thread out: it knows the leases on it.
        self._held_by = held_by

    @property
    def key(self) -> str:
        return self._key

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
        """The rows as this package reads them, each result under its call's own id and
        without a finished call that the application asks again."""
        return self._read(self.messages())

    @staticmethod
    def _read(entries: list[ThreadMessage]) -> list[ThreadMessage]:
        for reader in (rows_under_own_ids, without_calls_asked_again):
            entries = [
                entry if row is entry.message else replace(entry, message=row)
                for entry, row in zip(entries, reader(entries), strict=True)
            ]
        return entries

    def rows(self) -> list[dict[str, Any]]:
        """The stored messages as every reader takes them, one per message.

        A 0.5.x ``harness_replaced_step`` mark and a ``harness_answers_step``
        mark name a thread POSITION (``entry.position``); the readers take it
        as the row's place in this list, so it is mapped here (G-387 rounds 14
        and 15): a mark naming a position no row has names nothing. A tool
        result row the harness itself wrote reads with ``"harness": true``
        (:data:`~prism_harness.resume_rows.HARNESS`), and no other row does,
        whatever its stored message holds: only the harness's marks count.
        A host row that is nothing but a copy of earlier calls is no row, so
        it is not listed (the reference's view drops it; :meth:`messages`
        keeps the stored history as stored). Every other row is the stored
        one."""
        stored = self._store.get(self._key)
        entries = stored.get("messages") if stored is not None else None
        listed = [
            entry
            for entry in (entries if isinstance(entries, list) else [])
            if isinstance(entry, dict) and isinstance(entry.get("message"), dict)
        ]
        return _without_copied_rows(_readable(listed))

    def snapshot(self) -> tuple[list[dict[str, Any]], list[ThreadMessage]]:
        """:meth:`rows` and :meth:`messages` from ONE read of the store: the rows
        every reader takes, and the stored entries beside them (positions, run
        ids), index for index."""
        rows, held, _ = self._snapshot()
        return rows, held

    def _snapshot(
        self,
    ) -> tuple[list[dict[str, Any]], list[ThreadMessage], list[ThreadMessage]]:
        """:meth:`snapshot`, and beside it :meth:`_entries` of the same read."""
        entries = self.messages()
        held = [entry for entry in entries if entry.message.get("type") != UNREADABLE_ENTRY]
        return _as_read(entries)[0], held, self._read(entries)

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

        Every row is copied once to the plain data a store keeps; a value that
        is not plain data is refused, with nothing written.

        ``origin`` is internal to the harness; a host never passes it.
        """
        kind = _BY_HARNESS if origin is _HARNESS_RECORDING else _BY_APPLICATION
        return self._append(messages, run_id, kind)

    def _record_decision(
        self,
        message: Callable[[list[ThreadMessage]], dict[str, Any] | None],
        run_id: str | None,
    ) -> None:
        """Append the decision ``message`` makes of the stored rows, or nothing.

        Internal to the harness. The rows are read under the lock the decision
        is written under, so what is refused is judged on what is stored. A
        lapsed holder of the session's lease writes nothing.
        """

        def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
            decision = message(entries)
            return [] if decision is None else [decision]

        self._append(rows, run_id, _AS_DECISION)

    def _record_start(
        self,
        message: Callable[[list[ThreadMessage]], dict[str, Any] | None],
        run_id: str | None,
    ) -> bool:
        """Append the started row ``message`` makes of the stored rows, or
        nothing, and say whether it was written.

        Internal to the harness. The rows are read under the lock the row is
        written under, so a call starts only while the stored rows say it may,
        and only while the run still holds its lease.
        """

        def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
            start = message(entries)
            return [] if start is None else [start]

        return self._append(rows, run_id, _BY_HARNESS) != []

    def _append(
        self,
        messages: Sequence[dict[str, Any]] | Callable[[list[ThreadMessage]], list[dict[str, Any]]],
        run_id: str | None,
        kind: _Kind,
    ) -> list[ThreadMessage]:
        """THE write of the thread: these rows, or what a function makes of the
        stored entries, read and written under the thread's one lock. A write of
        the harness's own, made while this context holds the session's lease, is
        one step with the check that the lease is still ours: a lapsed holder
        writes nothing (``session_lock_lost``)."""
        if callable(messages):
            made = messages

            def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
                return [stored_form(row) for row in made(self._read(entries))]
        else:
            if not messages:
                return []
            # Every row copied ONCE to the plain data a store keeps, here at the
            # entry: every check below, and the write, use only that copy (a
            # value that is not plain data is refused, with nothing written).
            # A tool call, approval request or tool result whose own reads
            # disagree with that copy is refused here, before anything else.
            given = [host_row(row) for row in messages]

            def rows(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
                return given

        holder = self._held_by
        fence = None if kind is _BY_APPLICATION or holder is None else holder._fence("thread")
        beside = self._beside_a_live_run()
        # The session's offer, asked under the write's lock for a step that
        # parks: what is stored with the step below.
        offered = self._offer_probe

        def append() -> list[ThreadMessage]:
            stored = self._store.get(self._key) or {}
            existing = stored.get("messages")
            existing = existing if isinstance(existing, list) else []
            entries = [self._to_message(entry) for entry in existing]
            new = rows(entries)
            if not new:
                return []
            harness = kind is _BY_HARNESS
            readable, positions = _as_read(entries)
            batch: list[dict[str, Any]] = []
            for row in new:
                # Every stored step's approval requests carry their binding,
                # computed here and never taken as given, and each call is
                # stored as what ran, in the row and its tool-call items. The
                # offer is recorded against the step as every reader will take
                # it: a copied call is no call of the step.
                shaped = bound_step(as_ran(row))
                read = without_copied_calls(
                    [
                        *readable,
                        *(_flagged(done, harness) for done in batch),
                        _flagged(shaped, harness),
                    ]
                )[-1]
                batch.append(_with_offer(shaped, read, offered))
            # Every identifier as it is STORED, right before the write.
            for row in batch:
                stored_ids_exact(row)
            if beside and any(row.get("type") in SUPERSEDING for row in batch):
                _assert_nothing_open(self._read(entries))
            recorded_at = datetime.now(timezone.utc).isoformat()
            # An entry that is no object has no position, and is kept as it is.
            last = max(
                [sum(isinstance(entry, dict) for entry in existing), *positions],
                default=0,
            )
            appended = [
                {
                    "position": last + index + 1,
                    "message": message,
                    "run_id": run_id,
                    "recorded_at": recorded_at,
                    **kind,
                }
                for index, message in enumerate(batch)
            ]
            _put_fenced(self._store, self._key, {**stored, "messages": [*existing, *appended]})

            return [self._to_message(entry) for entry in appended]

        if fence is not None:
            # The lease check and the write, as ONE step.
            fenced = fence
            written: list[ThreadMessage] = self._store.with_lock(self._key, lambda: fenced(append))
            return written
        return self._store.with_lock(self._key, append)

    def _beside_a_live_run(self) -> bool:
        if self._held_by is not None:
            return self._held_by._beside_a_live_run()
        # A thread nobody handed out says no store of its session: its key decides.
        return any(hold.beside and f"{hold.key}:thread" == self._key for hold in HOLDS.get())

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
            harness=entry.get(WRITTEN_BY_HARNESS) is True,
            recorded_as=recorded_as if isinstance(recorded_as, str) else None,
        )


def _assert_nothing_open(entries: list[ThreadMessage]) -> None:
    """A row written beside another run that is still live must not move the
    conversation past a step whose calls are still open: refused, and the step's
    question and its answer stay for the run they belong to. A call a person approved
    counts while it runs, also behind a row of the application."""
    position = step_position(entries)
    if not position:
        return
    if approved_call_started(entries, position) or (
        not last_step_superseded(entries) and open_calls(entries, position)
    ):
        raise HarnessError.run_live()


def _as_read(entries: Sequence[ThreadMessage]) -> tuple[list[dict[str, Any]], list[int]]:
    """The entries as :func:`_readable` gives their rows, with each one's position."""
    held = [entry for entry in entries if entry.message.get("type") != UNREADABLE_ENTRY]
    listed = [
        {"position": entry.position, "message": entry.message, WRITTEN_BY_HARNESS: entry.harness}
        for entry in held
    ]
    return _readable(listed), [entry.position for entry in held]


#: The harness's own keys on an assistant row: read as ABSENT on a row the
#: harness did not write (G-387 round 16, ONE TRUST SIGNAL), as the
#: reference reads them; and the keys only this port's paused row carries
#: (the binding, the agent's spend, the run tree, the plan ledger, the
#: plan steps and the tool scope), which no host row may lend a resume either.
_STEP_MARKS = (
    "harness_steps_used",
    "harness_steps_left",
    "harness_binding",
    "harness_agent_spend",
    "harness_tree",
    "harness_plan_ledger",
    "harness_asked_for_plan",
    "harness_asked_subagents",
    "harness_tool_names",
)


def _readable(listed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Stored entries as every reader takes their rows: positions mapped
    (:func:`_indexed`), and each tool result row flagged
    :data:`~prism_harness.resume_rows.HARNESS` exactly when the harness wrote
    it -- a flag no stored message can carry for itself -- and each assistant
    row the same way (G-415: only the harness's own step is sent with its
    provider-native content unchecked). On an assistant row
    the harness did not write, its own keys (:data:`_STEP_MARKS` and each
    request's binding,
    :data:`~prism_harness.resume_rows.CALL_BINDING`) read as absent: a request
    with no binding binds its own step's call by position."""
    # Read as :meth:`Thread._read` does, so every reader sees the same calls and questions.
    read = without_calls_asked_again([Thread._to_message(entry) for entry in listed])
    rows = _indexed(read, [_position(e) for e in listed])
    flagged = [
        _flagged(row, entry.get(WRITTEN_BY_HARNESS) is True)
        for row, entry in zip(rows, listed, strict=True)
    ]
    # A host's exact copy of a call is no call, for every reader (G-418).
    return [row if isinstance(row, dict) else dict(row) for row in without_copied_calls(flagged)]


def _without_copied_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` (as :func:`_readable` reads them, index for index with the
    stored entries) without the rows that are nothing but a copy
    (:data:`~prism_harness.resume_rows.COPIED_ROW`), each mark's place
    re-mapped to the list it is in: a mark naming a dropped row names
    nothing (0). Unchanged when there is no such row."""
    dropped = [index for index, row in enumerate(rows) if row.get("type") == COPIED_ROW]
    if not dropped:
        return rows
    gone = set(dropped)
    place: dict[int, int] = {}
    kept = 0
    for index in range(len(rows)):
        if index in gone:
            continue
        kept += 1
        place[index + 1] = kept
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if index in gone:
            continue
        for key in (REPLACED_STEP, ANSWERS_STEP):
            mark = row.get(key)
            if isinstance(mark, dict) and type(mark.get("position")) is int:
                row = {**row, key: {**mark, "position": place.get(mark["position"], 0)}}
        out.append(row)
    return out


def _flagged(row: dict[str, Any], harness: bool) -> dict[str, Any]:
    """A tool result row with the read-only harness flag set exactly to
    ``harness`` (any copy of the key a message stored dropped); an assistant
    row the harness did not write without its own keys; every other row
    unchanged. Unchanged rows are the same objects."""
    if row.get("type") == "assistant":
        # The step's provider-native content is sent unchanged only on a row
        # the harness wrote (G-415): the flag says so, and no stored copy of
        # it counts.
        read = _unmarked_step(row) if not harness else row
        if harness:
            return {**read, HARNESS: True}
        if HARNESS in read:
            return {key: value for key, value in read.items() if key != HARNESS}
        return read
    if row.get("type") != "tool_result" or (not harness and HARNESS not in row):
        return row
    flagged = {key: value for key, value in row.items() if key != HARNESS}
    if harness:
        flagged[HARNESS] = True
    return flagged


def _unmarked_step(row: dict[str, Any]) -> dict[str, Any]:
    """An assistant row read without the harness's own keys."""
    requests = row.get("tool_approval_requests")
    bound = isinstance(requests, list) and any(
        isinstance(request, dict) and CALL_BINDING in request for request in requests
    )
    if not bound and not any(key in row for key in _STEP_MARKS):
        return row
    read = {key: value for key, value in row.items() if key not in _STEP_MARKS}
    if bound and isinstance(requests, list):
        read["tool_approval_requests"] = [
            {key: value for key, value in request.items() if key != CALL_BINDING}
            if isinstance(request, dict)
            else request
            for request in requests
        ]
    return read


def _position(entry: Mapping[str, Any]) -> int:
    position = entry.get("position")
    return position if type(position) is int else 0


def _indexed(rows: Sequence[dict[str, Any]], positions: Sequence[int]) -> list[dict[str, Any]]:
    """``rows`` with each replaced-step and answers-step mark's thread
    position mapped to its row's place among ``rows`` (from 1), or to 0 when
    no row of those holds that position. Unchanged rows are the same
    objects."""
    place: dict[int, int] = {}
    for index, position in enumerate(positions):
        place.setdefault(position, index + 1)
    out: list[dict[str, Any]] = []
    for row in rows:
        for key in (REPLACED_STEP, ANSWERS_STEP):
            mark = row.get(key)
            if isinstance(mark, dict) and type(mark.get("position")) is int:
                row = {**row, key: {**mark, "position": place.get(mark["position"], 0)}}
        out.append(row)
    return out
