"""The stored conversation a session is bound to."""

from __future__ import annotations

import secrets
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from prism_harness.errors import HarnessError
from prism_harness.plain import host_row, stored_form, stored_ids_exact
from prism_harness.stores.base import SessionStore
from prism_harness.thread_rows import (
    ANSWERS_STEP,
    CALL_BINDING,
    COPIED_ROW,
    HARNESS,
    REPLACED_STEP,
    UNSUPPLIED_AT_PARK,
    as_ran,
    bound_step,
    is_only_a_copy,
    is_tool_step,
    offer_digest,
    paired_requests,
    step_calls,
    superseding_denials,
    without_copied_calls,
)

__all__ = ["Thread", "ThreadMessage"]

#: A FENCE runs a thread write ATOMICALLY with the check that the lease the
#: run took on the thread's session is still the session's (G-387 round 18,
#: A1/G-414, G-472 W2b): under the lease key's own lock, so no other worker
#: can take the lease between the check and the write. It raises
#: :meth:`~prism_harness.errors.HarnessError.session_lock_lost` and writes
#: nothing when the lease is gone.
Fence = Callable[[Callable[[], Any]], Any]

#: The leases this context holds, by THREAD key: each its :data:`Fence`. Set by :meth:`~prism_harness.session.Session.lock` for the
#: callback it runs, and read only by the runtime's own writes.
_LEASES: ContextVar[dict[str, Fence]] = ContextVar("_LEASES", default={})  # noqa: B039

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


#: The threads this context's turns write BESIDE another run that is still
#: live (its run lease unexpired; G-387 round 18, A10): a new message there
#: may record its own rows, but a write of the runtime's that would deny a
#: call of the paused step (the live run's) is refused ``run_live`` and
#: stores nothing.
_CONCURRENT: ContextVar[dict[str, bool]] = ContextVar("_CONCURRENT", default={})  # noqa: B039

#: The flag on a stored thread ENTRY (beside ``run_id``, never inside the
#: message) saying the harness itself wrote the row, through its private
#: in-run write (G-406, G-387 round 15). Only such a row's marks are
#: honoured (:data:`~prism_harness.thread_rows.ANSWERS_STEP`), and nothing a
#: caller records can set it.
WRITTEN_BY_HARNESS = "harness"

#: The mark the harness's own park writes into the step it parks: a fresh
#: random value, kept also in the parking run's durable record. Only the
#: harness writes it; a caller's is dropped.
PARK_MARK_KEY = "harness_park_mark"


def _with_park_mark(message: dict[str, Any], harness: bool) -> dict[str, Any]:
    """The row as stored: never with a caller's park mark, and with a fresh
    one when the harness itself parks on it (:func:`_parks`, the readers'
    rule)."""
    if PARK_MARK_KEY in message:
        message = {name: value for name, value in message.items() if name != PARK_MARK_KEY}
    if harness and message.get("type") == "assistant" and _parks(message):
        message = {**message, PARK_MARK_KEY: secrets.token_hex(16)}
    return message


#: What a guarded write's guard is handed (the thread's rows, as read, and
#: each row's stored position) and returns: the rows to write, or None to
#: write nothing.
Guard = Callable[[list[dict[str, Any]], list[int]], Sequence[dict[str, Any]] | None]


#: The park mark and offer digest the last write the runtime made in each run
#: parked with, as that write made them: filled only by the in-run write that
#: stored the park row, taken (and removed) by
#: :meth:`~prism_harness.session.Session.remember_park_mark`. No caller
#: supplies either value (the reference's ``Thread::takeParkedIn``).
_PARKED_IN: dict[str, tuple[str, str]] = {}


def _note_parked(run_id: str, appended: Sequence[Mapping[str, Any]]) -> None:
    for entry in appended:
        message = entry.get("message")
        if isinstance(message, dict) and isinstance(message.get(PARK_MARK_KEY), str):
            _PARKED_IN[run_id] = (message[PARK_MARK_KEY], offer_digest(message))


def _take_parked_in(run_id: str) -> tuple[str, str] | None:
    """The park the last write in run ``run_id`` made, removed as it is read;
    None when none. Internal."""
    return _PARKED_IN.pop(run_id, None)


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
    fence = _LEASES.get().get(thread._key)
    return thread._append(messages, run_id, run_id, guard, fence)


@dataclass(frozen=True)
class ThreadMessage:
    #: Position in the conversation, from 1. Assigned by the thread, never by
    #: the caller.
    position: int
    #: The serialised message -- whatever ``prism-ai-core``'s ``message_from_dict``
    #: can rebuild.
    message: dict[str, Any]
    #: The run that produced it, when there was one. Says who wrote the row,
    #: never whether its marks count (G-387 round 16): see
    #: :attr:`written_by_harness`.
    run_id: str | None
    recorded_at: str
    #: Whether the harness itself wrote the row, through its private in-run
    #: write (or as the denial a superseding write made it write): the only
    #: rows whose harness marks count. Never set by a caller.
    written_by_harness: bool = False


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
    and the approval asked for it (none when there is no offer to ask: such
    a step can only be denied on resume); any other row carries no such
    key. The offer
    is asked here, under the write's lock."""
    if not _parks(read):
        if UNSUPPLIED_AT_PARK in row:
            return {key: value for key, value in row.items() if key != UNSUPPLIED_AT_PARK}
        return row
    if offered is None:
        # No runtime to ask: recorded with no record of what was supplied,
        # so the step can only be denied on resume (offer_probe_required).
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
        for request, index in paired_requests(read)
        if index is not None and isinstance(request.get("approval_id"), str)
    }
    unsupplied = [
        {"tool_call_id": call.get("id"), "approval_id": asked.get(index)}
        for index, call in enumerate(step_calls(read))
        if call.get("name") not in held
    ]
    return {**row, UNSUPPLIED_AT_PARK: unsupplied}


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
    ) -> None:
        self._store = store
        self._key = key
        # What the session's offer holds now (G-387 round 18, G-493): asked
        # by a write that parks a step. Set by the session that hands the
        # thread out, when a runtime serves it.
        self._offer_probe = offer_probe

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

        return [self._to_message(entry) for entry in entries if isinstance(entry, dict)]

    def rows(self) -> list[dict[str, Any]]:
        """The stored messages as every reader takes them, one per message.

        A 0.5.x ``harness_replaced_step`` mark and a ``harness_answers_step``
        mark name a thread POSITION (``entry.position``); the readers take it
        as the row's place in this list, so it is mapped here (G-387 rounds 14
        and 15): a mark naming a position no row has names nothing. A tool
        result row the harness itself wrote reads with ``"harness": true``
        (:data:`~prism_harness.thread_rows.HARNESS`), and no other row does,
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
        """:meth:`rows` and :meth:`messages` from ONE read of the store (G-387
        round 16): the rows every reader takes, and the stored entries beside
        them (positions, run ids), index for index."""
        stored = self._store.get(self._key)
        entries = stored.get("messages") if stored is not None else None
        listed = [
            entry
            for entry in (entries if isinstance(entries, list) else [])
            if isinstance(entry, dict) and isinstance(entry.get("message"), dict)
        ]
        return _readable(listed), [self._to_message(entry) for entry in listed]

    def count(self) -> int:
        return len(self.messages())

    def record(
        self, messages: Sequence[dict[str, Any]], run_id: str | None = None
    ) -> list[ThreadMessage]:
        """Append messages, in order, and return them with their positions.

        Read-and-write inside ONE lock. See the class docstring.

        A row that SUPERSEDES the paused step (DECISION B, G-387 round 13) is
        recorded after one denial for each of that step's calls that has no
        result, IN THE SAME WRITE: any assistant row with tool calls, and an
        assistant text row or a user row recorded outside the runs that own
        the step (see :func:`~prism_harness.thread_rows.superseding_denials`).
        A run id passed here is always outside. Nothing of the step runs after
        it, and no decision is accepted for it.

        A call the harness is RUNNING (its started row recorded, its result
        not yet; G-387 round 15) is answered-in-progress: it gets no denial,
        and its result pairs to it wherever it lands. So a row recorded here
        never waits on, and is never refused by, a resume in progress.
        """
        return self._append(messages, run_id, None)

    def _record_fenced(
        self, messages: Sequence[dict[str, Any]], run_id: str | None
    ) -> list[ThreadMessage]:
        """:meth:`record`, fenced by the lease this context holds on the
        thread's session (the session lock's, or a live turn's run lease),
        when it holds one: the check that the lease is still ours and the
        write are one step, and a lapsed holder writes nothing
        (``session_lock_lost``). A decision is recorded this way."""
        return self._append(messages, run_id, None, None, _LEASES.get().get(self._key))

    def _append(
        self,
        messages: Sequence[dict[str, Any]],
        run_id: str | None,
        inside: str | None,
        guard: Guard | None = None,
        fence: Fence | None = None,
    ) -> list[ThreadMessage]:
        if not messages and guard is None:
            return []
        # Every row copied ONCE to the plain data a store keeps, here at the
        # entry: every check below, and the write, use only that copy (a
        # value that is not plain data is refused, with nothing written).
        # A tool call, approval request or tool result whose own reads
        # disagree with that copy is refused here, before anything else.
        messages = [host_row(row) for row in messages]
        # The session's offer, asked under the write's lock for a step that
        # parks (G-493): what is stored with the step below.
        offered = self._offer_probe

        def append() -> list[ThreadMessage]:
            stored = self._store.get(self._key) or {}
            existing = [
                entry for entry in (stored.get("messages") or []) if isinstance(entry, dict)
            ]
            listed = [entry for entry in existing if isinstance(entry.get("message"), dict)]
            positions = [_position(entry) for entry in listed]
            # Read in index terms (see rows()); written as given.
            readable = _readable(listed)
            if guard is None:
                given = list(messages)
            else:
                allowed = guard(readable, positions)
                if allowed is None:
                    return []
                given = [stored_form(row) for row in allowed]
            # Every stored step's approval requests carry their binding (G-387
            # round 15), whoever records it: computed here, never taken as
            # given.
            # And each call stored as what ran, in the row and its tool-call
            # items (thr-0056, G-494): normalised here, at write time.
            # And the offer recorded against each step as every reader will
            # take it: a copied call is no call of the step (G-493).
            batch_in: list[dict[str, Any]] = []
            for row in given:
                shaped = bound_step(as_ran(row))
                read = without_copied_calls(
                    [
                        *readable,
                        *(_flagged(done, inside is not None) for done in batch_in),
                        _flagged(shaped, inside is not None),
                    ]
                )[-1]
                batch_in.append(_with_offer(shaped, read, offered))
            if not batch_in:
                return []
            # Every identifier as it is STORED, right before the write.
            for row in batch_in:
                stored_ids_exact(row)
            as_read = [_flagged(row, inside is not None) for row in _indexed(batch_in, positions)]
            original = {id(read): given for read, given in zip(as_read, batch_in, strict=True)}
            # Each row with whether the HARNESS wrote it: the runtime's own
            # rows, and the denials a superseding write makes the harness
            # write whoever triggered it (G-387 round 16): the only rows
            # whose marks count. A caller's own rows never.
            batch = [
                (original[id(row)], inside is not None) if id(row) in original else (row, True)
                for row in superseding_denials(
                    [(row, _owner_run(entry)) for row, entry in zip(readable, listed, strict=True)],
                    as_read,
                    run_id,
                    inside,
                    # A caller's row that is only a copy is no row: it
                    # replaces nothing (the reference's isOnlyACopy).
                    None if inside is not None else (lambda row: is_only_a_copy(readable, row)),
                )
            ]
            if len(batch) > len(batch_in) and _CONCURRENT.get().get(self._key):
                # A write beside a live run would deny a call of the paused
                # step, its step (G-387 round 18, A10): nothing is stored.
                raise HarnessError.run_live()
            recorded_at = datetime.now(timezone.utc).isoformat()
            last = max(
                [len(existing), *(_position(entry) for entry in existing)],
                default=0,
            )
            appended = [
                {
                    "position": last + index + 1,
                    "message": _with_park_mark(message, harness),
                    "run_id": run_id,
                    "recorded_at": recorded_at,
                    # The harness's own write, and only that.
                    **({WRITTEN_BY_HARNESS: True} if harness else {}),
                }
                for index, (message, harness) in enumerate(batch)
            ]
            document = {**stored, "messages": [*existing, *appended]}
            _put_fenced(self._store, self._key, document)
            if inside is not None:
                _note_parked(inside, appended)

            return [self._to_message(entry) for entry in appended]

        if fence is not None:
            # The lease check and the write, as ONE step (G-472 W2b).
            fenced = fence
            written: list[ThreadMessage] = self._store.with_lock(self._key, lambda: fenced(append))
            return written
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
    def _to_message(entry: dict[str, Any]) -> ThreadMessage:
        message = entry.get("message")

        if not isinstance(message, dict):
            raise HarnessError.unmappable_content(
                f"a stored thread entry has no message object (position {entry.get('position')})"
            )

        position = entry.get("position")
        run_id = entry.get("run_id")
        recorded_at = entry.get("recorded_at")

        return ThreadMessage(
            position=position if isinstance(position, int) else 0,
            message=message,
            run_id=run_id if isinstance(run_id, str) else None,
            recorded_at=recorded_at if isinstance(recorded_at, str) else "",
            written_by_harness=entry.get(WRITTEN_BY_HARNESS) is True,
        )


def _owner_run(entry: Mapping[str, Any]) -> str | None:
    """The run that may OWN a step through this entry (run-aware supersede):
    its run id when the harness wrote it, else None (G-387 round 16): a run id
    a caller passed never makes its row one of a run's own."""
    run_id = entry.get("run_id")
    return run_id if isinstance(run_id, str) and entry.get(WRITTEN_BY_HARNESS) is True else None


#: The harness's own keys on an assistant row: read as ABSENT on a row the
#: harness did not write (G-387 round 16, ONE TRUST SIGNAL), as the
#: reference reads them; and the keys only this port's paused row carries
#: (the binding, the agent's spend, the run tree, the plan ledger and the
#: tool scope), which no host row may lend a resume either.
_STEP_MARKS = (
    "harness_steps_used",
    "harness_steps_left",
    "harness_binding",
    "harness_agent_spend",
    "harness_tree",
    "harness_plan_ledger",
    "harness_tool_names",
    PARK_MARK_KEY,
)


def _readable(listed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Stored entries as every reader takes their rows: positions mapped
    (:func:`_indexed`), and each tool result row flagged
    :data:`~prism_harness.thread_rows.HARNESS` exactly when the harness wrote
    it -- a flag no stored message can carry for itself -- and each assistant
    row the same way (G-415: only the harness's own step is sent with its
    provider-native content unchecked). On an assistant row
    the harness did not write, its own keys (:data:`_STEP_MARKS` and each
    request's binding,
    :data:`~prism_harness.thread_rows.CALL_BINDING`) read as absent: a request
    with no binding binds its own step's call by position."""
    rows = _indexed([entry["message"] for entry in listed], [_position(e) for e in listed])
    flagged = [
        _flagged(row, entry.get(WRITTEN_BY_HARNESS) is True)
        for row, entry in zip(rows, listed, strict=True)
    ]
    # A host's exact copy of a call is no call, for every reader (G-418).
    return [row if isinstance(row, dict) else dict(row) for row in without_copied_calls(flagged)]


def _without_copied_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` (as :func:`_readable` reads them, index for index with the
    stored entries) without the rows that are nothing but a copy
    (:data:`~prism_harness.thread_rows.COPIED_ROW`), each mark's place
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
