"""One participant's live runtime, reconstructed per turn."""

from __future__ import annotations

import logging
import os
import re
import secrets
import socket
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, TypeVar

from prism_harness.address import ParticipantRef, SessionAddress
from prism_harness.address_index import (
    IndexedSessionStore,
    IndexLockScopeUnsupported,
    StoreAddressIndex,
    store_lock_rank,
)
from prism_harness.errors import HarnessError
from prism_harness.events import HarnessEvents, RunCancelled, RunCancelRequested
from prism_harness.pending_tools import RECORD_SUFFIX
from prism_harness.pending_tools import view as pending_view
from prism_harness.stores.base import SessionStore
from prism_harness.tasks import DEFAULT_LEASE_SECONDS, StoreTaskSource
from prism_harness.thread import (
    _CONCURRENT,
    _LEASES,
    _WRITE_LEASE,
    Thread,
    _put_fenced,
    _under_lease,
)
from prism_harness.thread_rows import (
    decided_unresolved_ids,
    ended_approval_ids,
    first_decisions,
    in_progress_calls,
    is_tool_step,
    last_tool_step,
    pending_approval_ids,
    requested_step,
    started_calls,
    superseded_approval_ids,
)

__all__ = ["CancelOutcome", "Participant", "Session"]


def _lease_record(lease: _TurnLease) -> dict[str, Any]:
    return {
        "token": lease.token,
        "run_id": lease.run_id,
        "holder": _holder(),
        "expires_at": lease_now() + lease.ttl_seconds,
        **({"exclusive": True} if lease.exclusive else {}),
    }


def _holder() -> str:
    return f"{socket.gethostname() or 'unknown-host'}:{os.getpid()}"


def _beside_expiry(lease: _TurnLease) -> int:
    return lease_now() + lease.ttl_seconds


def _live_beside(record: object) -> bool:
    """Whether ``record`` (a ``<sessionKey>:lease:beside`` value) names a turn
    still running beside another's lease: an entry whose expiry is ahead."""
    turns = record.get("turns") if isinstance(record, dict) else None
    return isinstance(turns, dict) and any(_live_lease({"expires_at": at}) for at in turns.values())


def _live_lease(record: object) -> bool:
    """Whether ``record`` (a ``<sessionKey>:lease`` value) is a live turn's
    run lease: it names an expiry still ahead. A bare fence token (a lock's,
    or the reaper's bump) is no run lease."""
    if not isinstance(record, dict):
        return False
    expires = record.get("expires_at")
    return isinstance(expires, int) and not isinstance(expires, bool) and expires > lease_now()


#: How many runs' trees a session keeps in its durable half (G-381).
_RUN_TREE_HISTORY = 20

#: How many run ids a session remembers (G-285), so cancel() can tell one of
#: its own earlier runs (``not-running``) from an id it never issued
#: (``refused``); and how many cancel flags it keeps. The PHP reference's bound.
RUN_HISTORY = 20

#: The run id this port issues: a lowercase RFC 4122 v4 UUID, matched in full
#: (G-285). Nothing is trimmed or folded first, so a padded, upper-cased or
#: newline-terminated copy of a real id is refused like a made-up one.
_RUN_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")

_SCOPE_RANKS = {"process": 0, "host": 1, "distributed": 2}

#: Beside a run slot that :meth:`Session.cancel` settled itself (a run parked
#: on a person, G-285): that cancel announced its end, so no process running
#: what is left of it announces it again.
_SETTLED_BY_CANCEL = "settled_by_cancel"


def lease_now() -> int:
    """Whole Unix seconds, the clock a run lease is written and judged by
    (the G-391.5 run owner's clock). Module-level so a test can move it."""
    return int(time.time())


@dataclass
class _TurnLease:
    """The run lease a live turn holds on its session (G-387 round 18, A10):
    the token in ``<sessionKey>:lease`` (the G-414 fence key) and how long
    each renewal keeps it."""

    session: Session
    token: str
    ttl_seconds: int
    run_id: str | None = None
    #: Held by the resume of a settled step: no new message runs beside it.
    exclusive: bool = False


#: The run leases this context's turns hold, by session key. A nested turn on
#: the same session (a tool's own send) shares its outer turn's lease.
_TURN_LEASES: ContextVar[dict[str, _TurnLease]] = ContextVar("_TURN_LEASES", default={})  # noqa: B039


#: The turns this context runs BESIDE another turn's live lease (a new
#: message holds no lease of its own), by session key: each is registered in
#: the lock store while it runs, so the resume of a settled step never takes
#: the session while one is in flight.
_BESIDE_TURNS: ContextVar[dict[str, _TurnLease]] = ContextVar("_BESIDE_TURNS", default={})  # noqa: B039


class _ResumeMovedOn(Exception):
    """A settled step's resume found the session moved on before its run
    began: it does nothing, and writes nothing."""


def renew_turn_leases(run_id: str | None = None) -> None:
    """Renew every run lease this context's turns hold, before a model step
    and before a tool (G-387 round 18, A10). A lease another worker took
    meanwhile (it lapsed) is left alone: the turn's next fenced write then
    finds it gone (G-414). A turn running beside another's lease renews its
    registration the same way."""
    for lease in _TURN_LEASES.get().values():
        if run_id is not None and lease.run_id is None:
            lease.run_id = run_id
        lease.session._renew_run_lease(lease)
    for lease in _BESIDE_TURNS.get().values():
        lease.session._renew_beside(lease)


R = TypeVar("R")


class CancelOutcome(str, Enum):
    """What :meth:`Session.cancel` did (G-285). The values are the wire
    strings every port returns."""

    #: The cancel flag is set: the run stops at its next step or tool, or, if
    #: it was parked on a person, it is settled now. A repeat cancel of a run
    #: still running answers ``ok`` again, and announces nothing.
    OK = "ok"
    #: The run is this session's and has ended, or its cancel was already
    #: settled (a repeat cancel of a parked run). Nothing changed.
    NOT_RUNNING = "not-running"
    #: This session has no run at all. Nothing changed.
    NO_TURN = "no-turn"
    #: These stores cannot hold a cancel lock every process sharing them sees.
    #: Nothing changed.
    UNSUPPORTED = "unsupported"
    #: Not a run id this session issued: malformed, forged, or another
    #: session's. Nothing changed.
    REFUSED = "refused"


@dataclass(frozen=True)
class Participant:
    """Who a session belongs to.

    A TYPE and an ID, not just an id: one application holds users and teams and
    bots, and ``7`` means a different participant in each. The reference gets
    the same pair from Eloquent's morph class and primary key.
    """

    type: str
    id: str | int


class OfferSource(Protocol):
    """What a parking write asks (G-387 round 18, G-493): the names of the
    tools ``session``'s offer holds now. ``AgentRuntime`` is one."""

    def offers_now(self, session: Session) -> frozenset[str]: ...


class HeldTools(Protocol):
    """What settles the held tools of a run a cancel reached (G-391.6 A):
    the runtime serving the session. Internal."""

    def settle_cancelled_tools(self, session: Session, run_id: str) -> None: ...

    def cancel_held_tools(self, session: Session, run_id: str) -> bool: ...


class Session:
    """RESOLVED, NEVER HELD.

    Nothing survives in memory between turns, so a fresh worker resolving the
    same address has to see the same active mode, the same model and the same
    conversation as whatever set them. Everything here reads through a store for
    that reason, rather than being an attribute that happens to be populated.

    State is split deliberately:

    - mode, model, provider and run bookkeeping are EPHEMERAL. Lose them and the
      next turn falls back to a default, which is a shrug.
    - the thread and stored capabilities are DURABLE.
    """

    def __init__(
        self,
        participant: Participant | ParticipantRef,
        scope: str,
        ephemeral: SessionStore,
        durable: SessionStore,
        ttl_seconds: float | None = None,
        agent: str | None = None,
        actor: object | None = None,
        address_index: StoreAddressIndex | None = None,
        max_addresses_per_participant: int | None = None,
    ) -> None:
        if isinstance(participant, ParticipantRef) and actor is None:
            raise ValueError("Typed participants require an explicit authorization actor.")
        self._participant = participant
        self._legacy_identity = agent is None and not isinstance(participant, ParticipantRef)
        self._legacy_scope = scope
        self._address = SessionAddress(participant, scope, agent)
        if address_index is None and (agent is not None or isinstance(participant, ParticipantRef)):
            address_index = StoreAddressIndex(durable, max_addresses_per_participant)
        self._actor = participant if actor is None else actor
        self._address_index = address_index
        self._raw_durable = durable
        self._ephemeral = (
            IndexedSessionStore(ephemeral, address_index, self._address, "ephemeral")
            if address_index is not None
            else ephemeral
        )
        self._durable = (
            IndexedSessionStore(durable, address_index, self._address, "durable")
            if address_index is not None
            else durable
        )
        self._ttl_seconds = ttl_seconds
        # Who says which tools this session's offer holds now (G-387 round
        # 18, G-493): the runtime the harness was given, or the one serving
        # the session. A write that parks a step asks it; with none, refused.
        self._offer_source: OfferSource | None = None
        self._cached_state: dict[str, Any] | None = None
        self._resolution_only = False
        self._resolved_mode: str | None = None
        # The runner start whose OWN run uses this Session object (G-387
        # round 11), and which Session objects count as this one: the
        # read-only views copied from it share the lineage.
        self._lineage = secrets.token_hex(8)
        self._own_start: str | None = None
        # The runner start THIS object committed (its (b) write), the only
        # one whose own-run view it may enter (G-387 round 12).
        self._committed_start: str | None = None
        self._lock_store = self._ephemeral
        if address_index is not None and store_lock_rank(durable) > store_lock_rank(ephemeral):
            self._lock_store = self._durable

    @property
    def address(self) -> SessionAddress:
        return (
            SessionAddress(self._participant, self._legacy_scope)
            if self._legacy_identity
            else self._address
        )

    @property
    def participant(self) -> Participant | ParticipantRef:
        return self._participant

    @participant.setter
    def participant(self, value: Participant | ParticipantRef) -> None:
        if not self._legacy_identity or isinstance(value, ParticipantRef):
            raise AttributeError("Named and ParticipantRef session identity is immutable")
        self._participant = value

    @property
    def scope(self) -> str:
        return self._legacy_scope if self._legacy_identity else self._address.scope

    @scope.setter
    def scope(self, value: str) -> None:
        if not self._legacy_identity:
            raise AttributeError("Named and ParticipantRef session identity is immutable")
        self._legacy_scope = value

    @property
    def agent(self) -> str | None:
        return self._address.agent

    @property
    def actor(self) -> object:
        return self._actor

    def key(self) -> str:
        """The address this session is resolved by.

        Participant AND scope, because one participant holds several unrelated
        conversations at once and they must not collide.

        The type is HASHED rather than interpolated, with sha1 truncated to 12
        characters -- byte for byte what the PHP reference produces. A class
        name contains backslashes there, which make for awkward store keys and
        leak the application's namespace layout into something visible in
        tooling. Matching the reference exactly is what lets a PHP app and a
        Python agent share ONE store and resolve the same session.
        """
        return self.address.session_key()

    # -- the ephemeral half ------------------------------------------------

    def mode(self) -> str | None:
        """The session's mode. One a runner start wrote is ABSENT until that
        start's task row is in the thread (G-387 round 10), like every other
        record the start writes: the mode it replaced is read meanwhile. The
        start's OWN run reads it on its own Session (round 11)."""
        if self._resolved_mode is not None:
            return self._resolved_mode
        return self._mode_of(self.state())

    def _mode_of(self, state: Mapping[str, Any]) -> str | None:
        if _MODE_PROVISIONAL in state:
            mark = state[_MODE_PROVISIONAL]
            if not (type(mark) is str and mark != "" and self._mark_confirmed(mark)):
                # Unconfirmed: the mode before the start. A mark that is not a
                # run id never confirms, and reads as no mode at all.
                prior = state.get(_MODE_PRIOR) if type(mark) is str and mark != "" else None
                return prior if isinstance(prior, str) else None
        value = state.get("mode")
        return value if isinstance(value, str) else None

    def using_mode(self, mode: str) -> Session:
        """Set the session's mode. Written by the host, it is confirmed: any
        mark a runner start left on the mode goes with the old value."""
        self._assert_writable()
        return self._update_state(
            lambda state: {
                **{
                    name: value
                    for name, value in state.items()
                    if name not in (_MODE_PROVISIONAL, _MODE_PRIOR)
                },
                "mode": mode,
            }
        )

    def model(self) -> str | None:
        return self._read_str("model")

    def using_model(self, model: str) -> Session:
        return self._write("model", model)

    def provider(self) -> str | None:
        return self._read_str("provider")

    def using_provider(self, provider: str) -> Session:
        return self._write("provider", provider)

    def state(self) -> dict[str, Any]:
        if self._cached_state is None:
            self._cached_state = self._ephemeral.get(self._ephemeral_key()) or {}
        return deepcopy(self._cached_state) if self._resolution_only else self._cached_state

    def forget(self) -> Session:
        self._assert_writable()
        """Drop the ephemeral half. THE CONVERSATION IS UNTOUCHED."""
        self._ephemeral.forget(self._ephemeral_key())
        self._cached_state = None
        return self

    # -- the durable half --------------------------------------------------

    def thread(self) -> Thread:
        self._assert_writable()
        return self._read_thread()

    def _read_thread(self) -> Thread:
        """The thread, for a read the read-only resolution view may make too."""
        store = (
            IndexedSessionStore(
                self._raw_durable, self._address_index, self.address, "durable", "thread"
            )
            if self._address_index is not None
            else self._durable
        )
        source = self._offer_source
        return Thread(
            store,
            f"{self.key()}:thread",
            None if source is None else (lambda: source.offers_now(self)),
            before_clear=self._refuse_while_pending,
        )

    def _refuse_while_pending(self) -> None:
        """A thread is not cleared while a turn waits on a tool that outlasts
        it (G-391.6 F8): its held step belongs to this conversation. Settle it
        first (complete it, let its deadline pass, or cancel the run)."""
        record = self.pending_tool_record()
        if record is not None and record.get("held"):
            raise HarnessError.awaiting_tool()

    def _served_by(self, source: OfferSource) -> Session:
        """Internal: the runtime serving this session, asked for its offer by
        a write that parks a step (G-493). The first one bound stays: the
        runtime the harness was given binds it as the session is handed
        out, and a runtime that later sends on the session never replaces
        it. With none registered, the first runtime to serve it answers."""
        if self._offer_source is None:
            self._offer_source = source
        return self

    def find_thread(self) -> Thread | None:
        thread = self.thread()
        return thread if thread.exists() else None

    def tasks(self, lease_seconds: float = DEFAULT_LEASE_SECONDS) -> StoreTaskSource:
        self._assert_writable()
        """This session's task list, in the DURABLE half.

        The same reasoning as :meth:`thread`, and the reason the address is the
        session key with a suffix: a restarted process resolves the same session,
        sees the same list, and finds any task its predecessor was holding either
        still leased or expired back to ``todo``. That is what "an agent that
        survives a reboot picks up where it left off" actually requires.

        Durable by construction -- the store manager already refused a volatile
        driver for this slot before the session existed, and
        :class:`~prism_harness.tasks.StoreTaskSource` checks again anyway,
        because a consumer can build one over any store it likes.
        """
        store = (
            IndexedSessionStore(
                self._raw_durable, self._address_index, self.address, "durable", "tasks"
            )
            if self._address_index is not None
            else self._durable
        )
        return StoreTaskSource(store, f"{self.key()}:tasks", lease_seconds=lease_seconds)

    def plan_store(self) -> SessionStore:
        """Where this session's agent plan is stored (G-360): the durable store,
        always. A half-finished plan that vanished on a deploy would read as
        finished. Internal; reach a plan through ``runtime.plan(session)``."""
        self._assert_writable()
        return self._durable

    def hold_plan_lock(self, ttl_seconds: float) -> Callable[[], None]:
        """Hold the plan driver's lock, so one advance runs at a time per session.

        A LEASE, not a callback lock, because an advance runs a whole model turn
        between taking it and giving it back: a record in the lock store, with a
        token and an expiry, written and removed under the store's own lock. A
        second holder while it stands raises ``HarnessError`` with code
        ``session_locked`` and does nothing. A holder that died releases it
        when ``ttl_seconds`` runs out. Returns the release, which removes only
        this holder's record and is safe to call twice.
        """
        self._assert_writable()
        store = self._lock_store
        key = f"{self.key()}:plan-advance"
        token = secrets.token_hex(16)

        def take() -> None:
            held = store.get(key)
            until = held.get("until") if isinstance(held, dict) else None
            if isinstance(until, (int, float)) and until > time.time():
                raise HarnessError.session_locked(key, 0)
            store.put(key, {"token": token, "until": time.time() + ttl_seconds}, ttl_seconds)

        store.with_lock(key, take, 10, 5)
        released = [False]

        def release() -> None:
            if released[0]:
                return
            released[0] = True

            def drop() -> None:
                held = store.get(key)
                if isinstance(held, dict) and held.get("token") == token:
                    store.forget(key)

            store.with_lock(key, drop, 10, 5)

        return release

    def capability(self, name: str) -> dict[str, Any] | None:
        stored = self._durable.get(self._durable_key()) or {}
        capabilities = stored.get("capabilities")
        capability = capabilities.get(name) if isinstance(capabilities, dict) else None
        return (
            (deepcopy(capability) if self._resolution_only else capability)
            if isinstance(capability, dict)
            else None
        )

    def child_refs(self) -> dict[str, dict[str, str] | None] | None:
        """The run tree and shared plan budget this session was last started
        under as a subagent child, or None for a session the runner never
        started (G-366). Every turn on the child that the runner did not start
        reads them, a new message as much as an answer to its approval, so no
        turn on it gets a fresh root budget.

        Internal: written by the runtime when the subagent runner starts a
        child run."""
        stored = self._durable.get(self._child_key())
        if isinstance(stored, dict) and not self._confirmed(stored):
            # A runner start that has not recorded its task: still a child the
            # runner started (so every turn on it is refused as a child with no
            # binding), and still in the run tree and plan budget it was last
            # CONFIRMED in (G-387 round 10). Keeping a tree or a plan budget
            # only narrows; reading none would let a later start drop them.
            return _refs_pair(stored.get(_CONFIRMED_REFS))
        refs = self._child_field("child_refs")
        if not isinstance(refs, dict):
            return None
        return {
            "tree": _stored_pair(refs.get("tree"), "session", "run"),
            "plan_ledger": _stored_pair(refs.get("plan_ledger"), "session", "plan"),
        }

    def child_binding(self) -> dict[str, Any] | None:
        """The provider and model binding the subagent runner gave this
        session's child runs, as stored (``ChildBinding.to_row()``), or None
        for a session the runner never started or one started before the
        binding was kept here.

        Kept in the DURABLE half, beside the thread and its pending approvals:
        a child is answered or sent a new message long after the ephemeral half
        may have expired.

        Internal: read by the runtime for every turn the runner did not start."""
        binding = self._child_field("child_binding")
        return deepcopy(binding) if isinstance(binding, dict) else None

    def child_depth(self) -> int:
        """The depth the subagent runner started this session's child run at,
        or 0 for a session the runner never started. Every later turn on the
        child runs at least this deep, so a resumed child cannot reset its
        nesting.

        Internal: read by the runtime."""
        depth = self._child_field("child_depth")
        return depth if type(depth) is int and depth > 0 else 0

    def child_ceiling(self) -> int | None:
        """The step ceiling the subagent runner started this session's child
        run with (G-387): the least of its declared ``max_steps``, what its
        parent had left and ``max_steps_ceiling``. Re-applied on every turn on
        the child the runner did not start, so a declaration holds however the
        child is resumed. None for a session the runner never started, or one
        started before the ceiling was saved.

        Internal: read by the runtime."""
        state, ceiling = self.child_ceiling_state()
        return ceiling if state == "valid" else None

    def child_ceiling_state(self) -> tuple[str, int | None]:
        """Whether this session saved a step ceiling (G-387): ``("valid", n)``
        for a whole number from 0 to 2^53-1, ``("absent", None)`` when none was
        ever saved, and ``("garbage", None)`` for any other value, which the
        runtime fails closed on rather than read as "never saved".

        Internal: read by the runtime."""
        present, ceiling = self._child_field_raw("child_ceiling")
        if not present:
            return "absent", None
        if type(ceiling) is int and 0 <= ceiling <= _MAX_SAFE_INTEGER:
            return "valid", ceiling
        return "garbage", None

    def claim_child_steps(
        self,
        run_id: str,
        now: int,
        hold_ttl: int,
        reset: bool,
        decide: Callable[[int | None], int],
    ) -> int | None:
        """Claim steps from the child's delegation budget, in ONE locked write
        (G-387): the steps this child has used since the runner last started
        it, counted durably beside its saved ceiling, plus every live hold.

        ``decide`` is handed that count (None when the stored count is
        missing or not one the harness wrote, or ``run_id`` already holds or
        was charged: the run then fails closed) and returns how many steps
        this run holds; the hold is kept under ``run_id`` until
        :meth:`settle_child_steps`. A hold older than ``hold_ttl`` is charged
        in full first and remembered per run, so a run that never settles can
        only over-charge the delegation, and one that settles late replaces
        that charge with what it took. ``reset`` (a runner start) is the only
        thing that writes a fresh count. Returns the count it decided on.

        Internal: called by the runtime when a run begins."""
        self._assert_writable()
        key = self._child_key()
        found: list[int | None] = [None]

        def change() -> None:
            stored = self._durable.get(key)
            current = dict(stored) if isinstance(stored, dict) else {}
            if reset:
                # A new delegation never resets under a turn still spending on
                # the child: refused here, in the same locked write, so no
                # check-then-act window lets a reset wipe a live hold.
                standing = _child_steps(current.get("child_steps"))
                if standing is not None and any(
                    now - hold["at"] < hold_ttl for hold in standing["holds"].values()
                ):
                    raise HarnessError(CHILD_TURN_LIVE, "A turn on this child is still running.")
            record: dict[str, Any] | None = (
                {"steps": 0, "holds": {}, "charged": {}}
                if reset
                else _child_steps(current.get("child_steps"))
                if self._confirmed(current)
                else None
            )
            if record is None or run_id in record["holds"] or run_id in record["charged"]:
                decide(None)
                return
            for hold_id, hold in list(record["holds"].items()):
                if now - hold["at"] >= hold_ttl:
                    del record["holds"][hold_id]
                    record["steps"] += hold["steps"]
                    record["charged"][hold_id] = hold["steps"]
            counted = record["steps"] + sum(hold["steps"] for hold in record["holds"].values())
            found[0] = counted
            taken = max(0, decide(counted))
            if taken > 0:
                record["holds"][run_id] = {"steps": taken, "at": now}
            self._durable.put(key, {**current, "child_steps": record})

        self._durable.with_lock(key, change, 10, 5)
        return found[0]

    def settle_child_steps(self, run_id: str, took: int) -> None:
        """Replace a run's charge on the child's delegation budget with the
        steps it took (G-387): its live hold, or the full charge its hold
        became when it expired, so a late settle is counted once. A record that
        is not one the harness wrote is left as it is, never repaired into a
        permissive one.

        Internal: called by the runtime when a run ends, parks or fails."""
        self._assert_writable()
        key = self._child_key()

        def change() -> None:
            stored = self._durable.get(key)
            current = dict(stored) if isinstance(stored, dict) else {}
            record = _child_steps(current.get("child_steps"))
            if record is None:
                return
            if run_id in record["holds"]:
                del record["holds"][run_id]
            elif run_id in record["charged"]:
                record["steps"] = max(0, record["steps"] - record["charged"].pop(run_id))
            else:
                return
            record["steps"] += max(0, took)
            self._durable.put(key, {**current, "child_steps": record})

        self._durable.with_lock(key, change, 10, 5)

    def child_live_hold(self, now: int, hold_ttl: int) -> bool:
        """Whether a turn on this child holds steps from its delegation budget
        right now (a hold younger than ``hold_ttl``). Read only.

        Internal: read by the subagent runner before it starts the child."""
        stored = self._durable.get(self._child_key())
        record = _child_steps(stored.get("child_steps")) if isinstance(stored, dict) else None
        return record is not None and any(
            now - hold["at"] < hold_ttl for hold in record["holds"].values()
        )

    def remember_child_binding(
        self, binding: dict[str, Any], depth: int = 0, ceiling: int | None = None
    ) -> Session:
        """Internal: save the binding the runner gave a child run, the depth
        it started at and its step ceiling, in the session's durable half. A
        runner start always overwrites what an earlier start saved."""
        self._assert_writable()
        depth = depth if type(depth) is int and depth > 0 else 0
        ceiling = ceiling if type(ceiling) is int and ceiling >= 0 else None
        if (
            self._child_field("child_binding") != binding
            or self.child_depth() != depth
            or self.child_ceiling() != ceiling
        ):
            self._write_child(
                {"child_binding": deepcopy(binding), "child_depth": depth, "child_ceiling": ceiling}
            )
        return self

    def remember_child_refs(
        self, tree: dict[str, str] | None, plan_ledger: dict[str, str] | None
    ) -> Session:
        """Internal: save the run tree and plan budget a runner-started child
        run belongs to, in the session's durable half."""
        self._assert_writable()
        refs = {
            "tree": None if tree is None else dict(tree),
            "plan_ledger": None if plan_ledger is None else dict(plan_ledger),
        }
        if self._child_field("child_refs") != refs:
            self._write_child({"child_refs": refs})
        return self

    def start_child(
        self,
        run_id: str,
        now: int,
        hold_ttl: int,
        steps: int,
        binding: dict[str, Any],
        depth: int,
        ceiling: int | None,
        refs: dict[str, dict[str, str] | None],
        mode: str | None = None,
        recheck: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """A runner start's child records, in ONE locked write (G-387 start
        gate): a fresh delegation count with this run holding ``steps``, the
        binding, the depth, the step ceiling, the run tree and plan budget
        references, and the session ``mode`` the child runs in. Refused
        (``child_turn_live``) with nothing written while a turn on the child
        holds steps from its delegation, re-checked here, in the same write, so
        a resume claiming since the gate read it is never wiped. ``recheck``
        runs inside the same lock before anything is written; whatever it
        raises refuses the write (the runtime re-reads the child's pending
        approvals there).

        Everything it writes is marked ``provisional`` with ``run_id``: every
        reader treats it as absent until that run's task row is in the thread
        (:meth:`child_provisional`), so a start that fails before then needs
        no second write to stay harmless.

        Returns what :meth:`undo_child_start` needs to put the child back: the
        records as they were before this write, and what it wrote.

        Internal: called by the runtime once the start gate let a start through
        and its tree hold is taken."""
        self._assert_writable()
        key = self._child_key()
        depth = depth if type(depth) is int and depth > 0 else 0
        ceiling = ceiling if type(ceiling) is int and ceiling >= 0 else None
        taken = max(0, steps)
        handle: dict[str, Any] = {}

        def change() -> None:
            stored = self._durable.get(key)
            current = dict(stored) if isinstance(stored, dict) else {}
            standing = _child_steps(current.get("child_steps"))
            if standing is not None and any(
                now - hold["at"] < hold_ttl for hold in standing["holds"].values()
            ):
                raise HarnessError(CHILD_TURN_LIVE, "A turn on this child is still running.")
            if recheck is not None:
                recheck()
            legacy = self._durable.get(self._durable_key()) or {}
            for name in ("child_binding", "child_depth", "child_ceiling", "child_refs"):
                if name not in current and name in legacy:
                    current[name] = deepcopy(legacy[name])
            # The refs a reader sees while this start is unconfirmed: the last
            # CONFIRMED ones (G-387 round 10), carried over an earlier start
            # that never confirmed either.
            confirmed_refs = (
                current.get(_CONFIRMED_REFS)
                if isinstance(stored, dict) and not self._confirmed(stored)
                else current.get("child_refs")
            )
            written = {
                **current,
                "child_steps": {
                    "steps": 0,
                    "holds": {run_id: {"steps": taken, "at": now}} if taken > 0 else {},
                    "charged": {},
                },
                # Everything here is ABSENT to every reader until this run's
                # task row is in the thread (G-387 round 9).
                _PROVISIONAL: run_id,
                _CONFIRMED_REFS: _refs_pair(confirmed_refs),
                "child_binding": deepcopy(binding),
                "child_depth": depth,
                "child_ceiling": ceiling,
                "child_refs": {
                    "tree": None if refs.get("tree") is None else dict(refs["tree"] or {}),
                    "plan_ledger": None
                    if refs.get("plan_ledger") is None
                    else dict(refs["plan_ledger"] or {}),
                },
            }
            before: dict[str, Any] = {}
            self._durable.put(key, written)
            if mode is not None:
                try:
                    # Provisional too (G-387 round 10): absent, with the mode
                    # a reader sees now kept beside it, until the task row.
                    # Taken from the state AS STORED at this write, under the
                    # state lock (review R1): never a read from before it.
                    def provisional(state: dict[str, Any]) -> dict[str, Any]:
                        before.update(state)
                        return {
                            **state,
                            "mode": mode,
                            _MODE_PROVISIONAL: run_id,
                            _MODE_PRIOR: self._mode_of(state),
                        }

                    self._update_state(provisional)
                except BaseException:
                    # One write: the child's records go back with the mode.
                    if isinstance(stored, dict):
                        self._durable.put(key, stored)
                    else:
                        self._durable.forget(key)
                    raise
            handle.update(
                {
                    "prior": deepcopy(stored) if isinstance(stored, dict) else None,
                    "written": deepcopy(written),
                    "mode_before": {
                        name: before[name]
                        for name in ("mode", _MODE_PROVISIONAL, _MODE_PRIOR)
                        if name in before
                    },
                    "mode_written": mode,
                }
            )

        self._durable.with_lock(key, change, 10, 5)
        self._committed_start = run_id
        return handle

    def undo_child_start(self, run_id: str, handle: Mapping[str, Any]) -> None:
        """Put a child back as it was before :meth:`start_child`, when the
        start failed before its task was recorded (G-387). Housekeeping only:
        what :meth:`start_child` wrote is provisional, absent to every reader
        until a task row confirms it, so whether this lands changes nothing.
        In ONE locked write,
        and only what is still exactly what that write left. A record another
        writer changed since is never clobbered; only this run's own hold is
        removed from it. The same for the session mode.

        Internal: called by the runtime."""
        self._assert_writable()
        key = self._child_key()

        def change() -> None:
            stored = self._durable.get(key)
            if stored == handle.get("written"):
                prior = handle.get("prior")
                if isinstance(prior, dict):
                    self._durable.put(key, deepcopy(prior))
                else:
                    self._durable.forget(key)
            elif isinstance(stored, dict):
                record = _child_steps(stored.get("child_steps"))
                if record is not None and run_id in record["holds"]:
                    del record["holds"][run_id]
                    self._durable.put(key, {**stored, "child_steps": record})
            written_mode = handle.get("mode_written")
            if written_mode is None:
                return

            def undone(current: dict[str, Any]) -> dict[str, Any]:
                # Checked against the state AS STORED at this write, under the
                # state lock (review R1): a mode another worker set since the
                # start is never clobbered.
                if current.get("mode") != written_mode or current.get(_MODE_PROVISIONAL) != run_id:
                    return current
                for name in ("mode", _MODE_PROVISIONAL, _MODE_PRIOR):
                    current.pop(name, None)
                mode_before = handle.get("mode_before")
                if isinstance(mode_before, dict):
                    current.update(deepcopy(mode_before))
                return current

            self._update_state(undone)

        self._durable.with_lock(key, change, 10, 5)

    def _child_key(self) -> str:
        """What the subagent runner saves about this session as a child (its
        binding, depth and run tree references) lives under a key of its own,
        never in the session's durable record, where a host keeps state
        (capabilities) another process may change while the runner writes."""
        return f"{self.key()}:child"

    def child_provisional(self) -> bool:
        """Whether this session's child records were written by a runner start
        whose task row is not in the thread (G-387 round 9). Every reader then
        treats them as ABSENT: no binding, no depth, no saved ceiling, no
        delegation count, no run tree or plan references, while the session
        still reads as a child the runner started, so the fail-closed rules
        for a linked child with no binding apply. A mark that is not a run id
        never confirms. Records with no mark (written before the mark existed,
        or confirmed since) read as they are.

        Internal: read by the runtime."""
        stored = self._durable.get(self._child_key())
        return isinstance(stored, dict) and not self._confirmed(stored)

    def _confirmed(self, stored: Mapping[str, Any]) -> bool:
        """Whether a record carrying a ``provisional`` run id is confirmed:
        that run's task row (a user row recorded under its id) is in the
        thread. Confirmation is only ever READ from the thread, never written,
        so no failed write can leave an unconfirmed start in force."""
        if _PROVISIONAL not in stored:
            return True
        run_id = stored[_PROVISIONAL]
        return type(run_id) is str and run_id != "" and self._mark_confirmed(run_id)

    def _mark_confirmed(self, run_id: str) -> bool:
        """Whether a ``provisional`` mark naming ``run_id`` reads as confirmed
        HERE: inside that start's own run, on its own Session (G-387 round
        11), or anywhere once its task row is in the thread."""
        return self._own_run_is(run_id) or run_id in self._task_runs()

    def _own_run_is(self, run_id: str) -> bool:
        """Whether this Session object is the one a runner start's own run
        ``run_id`` uses, and that run is the one in progress in this context.
        Every other reader (a fresh Session, another thread, or an entry point
        such as a host turn or a decision, which leaves the start's run
        first) keeps the provisional rule."""
        return (
            self._own_start is not None
            and run_id == self._own_start
            and _OWN_START.get() == (self._lineage, run_id)
        )

    def enter_own_start(self, run_id: str) -> Callable[[], None]:
        """The resolved view of a runner start's OWN run (G-387 round 11):
        from its commit (b) to the end of that run, every reader of this
        Session object in that run reads what the start committed (its mode,
        binding, refs, depth, ceiling and run), as if its task row already
        existed. Nothing is written. Returns the leave, which clears it and
        is safe to call twice.

        Only the Session object whose :meth:`start_child` committed
        ``run_id`` enters it (G-387 round 12): on any other object, whatever
        run id it is handed (one read from storage, a crash's residue still
        marked running), nothing is entered and every reader keeps the
        provisional rule. And only until that run ends (round 13): the leave
        forgets the commit, so the committing object cannot re-enter the view
        on its own crash residue either.

        Internal: entered by the runtime."""
        if self._committed_start is None or self._committed_start != run_id:
            return _nothing_entered
        self._own_start = run_id
        token = _OWN_START.set((self._lineage, run_id))
        left = [False]

        def leave() -> None:
            if left[0]:
                return
            left[0] = True
            self._own_start = None
            # The start's run is over (G-387 round 13): this object never
            # enters that view again, not even on its own crash residue.
            if self._committed_start == run_id:
                self._committed_start = None
            _OWN_START.reset(token)

        return leave

    def _task_runs(self) -> set[str]:
        """The run ids the thread holds a task row (a user row) for. Read
        only: never allocates the thread."""
        store = (
            IndexedSessionStore(
                self._raw_durable, self._address_index, self.address, "durable", "thread"
            )
            if self._address_index is not None
            else self._durable
        )
        return {
            entry.run_id
            for entry in Thread(store, f"{self.key()}:thread").messages()
            if entry.run_id is not None and entry.message.get("type") == "user"
        }

    def confirm_child_start(self, run_id: str) -> None:
        """Housekeeping once a runner start's task row is recorded: drop the
        ``provisional`` mark from the child's records and its run state. The
        task row is the authority; whether this write lands changes nothing.

        Internal: called by the runtime, best effort."""
        self._assert_writable()
        key = self._child_key()

        def change() -> None:
            stored = self._durable.get(key)
            if isinstance(stored, dict) and stored.get(_PROVISIONAL) == run_id:
                self._durable.put(
                    key,
                    {
                        name: value
                        for name, value in stored.items()
                        if name not in (_PROVISIONAL, _CONFIRMED_REFS)
                    },
                )

        self._durable.with_lock(key, change, 10, 5)
        # Confirmed: a reused run id no longer carries an earlier run's
        # held-cancel mark (G-391.6 r6). Best effort like the rest of this;
        # the mark is also bound to the run it was written for.
        self._forget_held_cancel(run_id)

        def confirmed(state: dict[str, Any]) -> dict[str, Any]:
            run = state.get("run")
            if isinstance(run, dict) and run.get("id") == run_id and _PROVISIONAL in run:
                state["run"] = {
                    name: value
                    for name, value in run.items()
                    if name not in (_PROVISIONAL, _PREVIOUS)
                }
            if state.get(_MODE_PROVISIONAL) == run_id:
                state.pop(_MODE_PROVISIONAL, None)
                state.pop(_MODE_PRIOR, None)
            return state

        self._update_state(confirmed)

    def _child_field(self, name: str) -> Any:
        """A saved child field: from the child key, or, for a child saved
        before that key existed, from the session's durable record. A
        provisional record (:meth:`child_provisional`) holds nothing."""
        stored = self._durable.get(self._child_key())
        if isinstance(stored, dict) and not self._confirmed(stored):
            return None
        if isinstance(stored, dict) and name in stored:
            return stored[name]
        legacy = self._durable.get(self._durable_key()) or {}
        return legacy.get(name)

    def _child_field_raw(self, name: str) -> tuple[bool, Any]:
        """Whether a child field was saved at all, and its value. A
        provisional record (:meth:`child_provisional`) saved nothing."""
        stored = self._durable.get(self._child_key())
        if isinstance(stored, dict) and not self._confirmed(stored):
            return False, None
        if isinstance(stored, dict) and name in stored:
            return True, stored[name]
        legacy = self._durable.get(self._durable_key()) or {}
        return (name in legacy), legacy.get(name)

    def _write_child(self, fields: dict[str, Any]) -> None:
        """One locked change to the child key. A field never written there yet
        is carried over from the legacy record, so the key is complete once
        written."""
        key = self._child_key()

        def change() -> None:
            stored = self._durable.get(key)
            current = dict(stored) if isinstance(stored, dict) else {}
            legacy = self._durable.get(self._durable_key()) or {}
            for name in ("child_binding", "child_depth", "child_ceiling", "child_refs"):
                if name not in current and name in legacy:
                    current[name] = deepcopy(legacy[name])
            self._durable.put(key, {**current, **fields})

        self._durable.with_lock(key, change, 10, 5)

    def using_capability(self, name: str, state: dict[str, Any]) -> Session:
        return self._write_capabilities(lambda capabilities: {**capabilities, name: state})

    def forget_capability(self, name: str) -> Session:
        return self._write_capabilities(
            lambda capabilities: {k: v for k, v in capabilities.items() if k != name}
        )

    # -- runs ---------------------------------------------------------------

    def run(self) -> dict[str, Any] | None:
        """The session's current run. A run a runner start began is ABSENT
        until its task row is in the thread (G-387 round 9): the run it
        replaced is read instead, so a start that failed before its task row
        never stands in for the run the child is parked on.

        A run a person cancelled (G-285) reads ``status`` ``cancelled`` once
        nothing is running it, even when no process wrote that: a run that
        ended in a run tree a person cancelled, or one parked on a person."""
        run = self._current_run()
        return None if run is None else self._with_cancel(run)

    def _with_cancel(self, run: dict[str, Any]) -> dict[str, Any]:
        # A cancelled run says why it ended wherever it reads cancelled (R5):
        # failure ``cancelled``, as for a run a cancel stopped while running.
        status, run_id = run.get("status"), run.get("id")
        if status == "cancelled":
            return run if run.get("failure") == "cancelled" else {**run, "failure": "cancelled"}
        if not isinstance(run_id, str):
            return run
        if status != "running" and self.cancel_requested_for(run_id):
            return {**run, "status": "cancelled", "failure": "cancelled"}
        # A run parked on a person stays ``running`` in its slot in this port:
        # one parked in a tree a person cancelled reads cancelled too.
        if status == "running" and self.cancel_requested_for(run_id) and self._parked_on(run_id):
            return {**run, "status": "cancelled", "failure": "cancelled"}
        return run

    def _current_run(self) -> dict[str, Any] | None:
        """The current run as stored, without the cancel reading of :meth:`run`."""
        return self._run_of(self.state())

    def _run_of(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """:meth:`_current_run`, read from ``state`` (the state as stored at a
        write)."""
        run = state.get("run")
        if not isinstance(run, dict) or not isinstance(run.get("id"), str):
            return None
        if _PROVISIONAL in run and not (
            run.get(_PROVISIONAL) == run["id"] and self._mark_confirmed(run["id"])
        ):
            previous = run.get(_PREVIOUS)
            return (
                previous
                if isinstance(previous, dict)
                and isinstance(previous.get("id"), str)
                and _PROVISIONAL not in previous
                else None
            )
        return self._with_held_cancel(run)

    def begin_run(
        self,
        run_id: str,
        mode: str,
        provider: str,
        model: str,
        tree: dict[str, str] | str = "none",
        depth: int = 0,
        provisional: bool = False,
        parent_run_id: str | None = None,
        root_run_id: str | None = None,
        resumes: str | None = None,
    ) -> Session:
        """``resumes`` (the resume of a settled step: the run that went
        pending): the run begins only while the run slot, as stored at this
        write, still holds that run waiting on its tools; otherwise nothing is
        written and :class:`_ResumeMovedOn` is raised. A resume never writes
        its run over another turn's.

        ``tree`` and ``depth`` are the run's membership (G-381): the run tree
        it belongs to (``{session, run}``, ``host`` or ``none``) and how deep it
        is, decided once when the run begins. Also kept durably, by run id,
        so the root that resumes a run parked on approvals stays in the tree
        that run began in, whatever became of the ephemeral half
        (:meth:`resumed_run_tree`).

        ``provisional`` (a runner start): the run state and the run-tree
        history entry are absent to every reader until the run's task row is
        in the thread (G-387 round 9); :meth:`run` reads the run it replaced
        meanwhile.

        ``parent_run_id`` and ``root_run_id`` are the run's tags, kept so a
        cancel from another process carries them on its events (G-285). The
        run id also joins a bounded history (``run_history``), so cancel()
        answers ``not-running`` for one of this session's earlier runs."""
        self._assert_writable()
        # Read first, so a resume that moved on writes nothing at all; the
        # state write below decides again on the slot as stored then.
        if resumes is not None and self.run_status(resumes) != "awaiting_tool":
            raise _ResumeMovedOn
        member: dict[str, Any] = {
            "tree": dict(tree) if isinstance(tree, dict) else tree,
            "depth": depth,
        }
        if provisional:
            member[_PROVISIONAL] = run_id
        else:
            self._forget_held_cancel(run_id)
        self._remember_run_tree(run_id, member)
        run: dict[str, Any] = {
            "id": run_id,
            "status": "running",
            "mode": mode,
            "provider": provider,
            "model": model,
            "tree": dict(tree) if isinstance(tree, dict) else tree,
            "depth": depth,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "parent_run_id": parent_run_id,
            "root_run_id": root_run_id if root_run_id is not None else run_id,
        }

        def begun(state: dict[str, Any]) -> dict[str, Any]:
            if resumes is not None:
                slot = self._run_of(state)
                if (
                    slot is None
                    or slot.get("id") != resumes
                    or slot.get("status") != "awaiting_tool"
                ):
                    raise _ResumeMovedOn
            # The run it replaces, and the run history, as STORED at this
            # write, never a cached copy.
            marks = (
                {_PROVISIONAL: run_id, _PREVIOUS: deepcopy(self._run_of(state))}
                if provisional
                else {}
            )
            stored = state.get("run_history")
            history = (
                [entry for entry in stored if isinstance(entry, str)]
                if isinstance(stored, list)
                else []
            )
            history = list(
                dict.fromkeys([entry for entry in history if entry != run_id] + [run_id])
            )
            return {
                **state,
                "run_history": history[-RUN_HISTORY:],
                "run": {**marks, **run},
            }

        return self._update_state(begun)

    def resumed_run_tree(self, prompt: str) -> dict[str, str] | None:
        """The durable run tree the run parked on this session's approvals
        began in (G-381), for a turn with no new message that resumes it; None
        for a new message, a session parked on nothing, or a run in the host's
        tree, in none, or no longer remembered.

        Internal: read by the runtime when a run begins."""
        if prompt != "":
            return None
        for entry in reversed(self.thread().messages()):
            row = entry.message
            kind = row.get("type")
            if kind == "user":
                return None
            if kind != "assistant":
                continue
            requests = row.get("tool_approval_requests")
            if not isinstance(requests, list) or not any(
                isinstance(request, dict) for request in requests
            ):
                return None
            return self._run_tree(entry.run_id) if entry.run_id else None
        return None

    def _parked_run_ids(self) -> set[str]:
        """The runs that issued the approvals this session's thread is parked
        on: the paused row's run, or none."""
        for entry in reversed(self.thread().messages()):
            kind = entry.message.get("type")
            if kind == "user":
                return set()
            if kind != "assistant":
                continue
            requests = entry.message.get("tool_approval_requests")
            paused = isinstance(requests, list) and any(isinstance(r, dict) for r in requests)
            return {entry.run_id} if paused and entry.run_id else set()
        return set()

    def _run_trees_key(self) -> str:
        """The run trees live under a key of their own, never in the session's
        durable record, where a host keeps state (capabilities, the child
        binding) another process may change while a run starts."""
        return f"{self.key()}:run-trees"

    def _remember_run_tree(self, run_id: str, member: dict[str, Any]) -> None:
        """Keep a run's tree under the run-trees key, in one locked change:
        the newest runs by an explicit sequence, and always the run the thread
        is parked on, so a retried resume never forgets the tree it belongs
        to."""
        key = self._run_trees_key()
        parked = self._parked_run_ids()

        def change() -> None:
            stored = self._durable.get(key) or {}
            runs = stored.get("runs") if isinstance(stored.get("runs"), dict) else {}
            assert isinstance(runs, dict)
            # An earlier runner start's entry whose task row never landed is
            # absent (G-387 round 9): dropped, never kept in place of a run
            # the history should hold.
            tasks: set[str] | None = None
            for held, entry in list(runs.items()):
                if isinstance(entry, dict) and _PROVISIONAL in entry:
                    tasks = self._task_runs() if tasks is None else tasks
                    if not (entry.get(_PROVISIONAL) == held and held in tasks):
                        runs = {name: kept for name, kept in runs.items() if name != held}
            last = stored.get("seq")
            seq = last + 1 if type(last) is int else 1
            runs = {**runs, run_id: {**member, "seq": seq}}

            def order(item: tuple[str, Any]) -> int:
                at = item[1].get("seq") if isinstance(item[1], dict) else None
                return at if type(at) is int else 0

            kept: dict[str, Any] = {}
            for held, entry in sorted(runs.items(), key=order, reverse=True):
                if len(kept) < _RUN_TREE_HISTORY or held in parked:
                    kept[held] = entry
            self._durable.put(key, {"seq": seq, "runs": kept})

        self._durable.with_lock(key, change, 10, 5)

    def _run_tree(self, run_id: str) -> dict[str, str] | None:
        stored = self._durable.get(self._run_trees_key()) or {}
        runs = stored.get("runs")
        recorded = runs.get(run_id) if isinstance(runs, dict) else None
        if (
            isinstance(recorded, dict)
            and _PROVISIONAL in recorded
            and not (recorded.get(_PROVISIONAL) == run_id and self._mark_confirmed(run_id))
        ):
            return None
        tree = recorded.get("tree") if isinstance(recorded, dict) else None
        return _stored_pair(tree, "session", "run")

    def complete_run(
        self, run_id: str, finish_reason: str, tool_calls: Sequence[str] = ()
    ) -> Session:
        """``tool_calls`` is the NAMES of the tools this run invoked, in order.

        NAMES ONLY, and that boundary is deliberate. "Which tools did this run
        reach for" is what an operator needs to audit a guardrail, and a tool
        name is not PII. ARGUMENTS are -- ``prism-opentelemetry`` already
        carries them behind an opt-in capture gate with a length cap, and
        recording them a second time here, ungated, would quietly undo that
        decision for everyone who installed both.
        """
        self.end_run(
            run_id, "completed", {"finish_reason": finish_reason, "tool_calls": list(tool_calls)}
        )
        return self

    def fail_run(self, run_id: str, failure: str) -> Session:
        self.end_run(run_id, "failed", {"failure": failure})
        return self

    def end_run(self, run_id: str, status: str, extra: dict[str, Any]) -> tuple[str, bool]:
        """The run's terminal write, under the cancel lock (G-285).

        A cancel that set the run's flag (or marked its run tree) before this
        point ends the run ``cancelled``, recording what it would otherwise
        have ended as in ``ended_as``, even when its last step had already
        finished: a cancel that returned ``ok`` is never followed by a run
        that reads ``completed``. Returns the status the run ended with, and
        whether this process announces ``run.cancelled`` for it: never for a
        run :meth:`cancel` settled itself, which announced it.

        Internal: written by the runtime."""

        return self._under_cancel_lock(lambda: self._write_run_end(run_id, status, extra))

    def _write_run_end(self, run_id: str, status: str, extra: dict[str, Any]) -> tuple[str, bool]:
        """:meth:`end_run`'s write. The CALLER holds the cancel lock, which is
        never taken twice: :meth:`end_run` takes it for this alone."""
        self._cached_state = None
        stored = self.state().get("run")
        if (
            isinstance(stored, dict)
            and stored.get("id") == run_id
            and stored.get("status") == "cancelled"
        ):
            # Already ended cancelled: by this process's own last write
            # (announced once, here) or by a cancel that settled it.
            return "cancelled", stored.get(_SETTLED_BY_CANCEL) is not True
        final, details = status, extra
        if status != "cancelled" and self.cancel_requested_for(run_id):
            final, details = "cancelled", {"failure": "cancelled", "ended_as": status}
        self._finish_run(run_id, final, details)
        return final, final == "cancelled"

    def cancel_run(self, run_id: str) -> bool:
        """End a run as cancelled (G-285). Returns whether this process
        announces ``run.cancelled`` for it. Internal: called by the runtime
        when a cancel stopped the run."""
        return self.end_run(run_id, "cancelled", {"failure": "cancelled"})[1]

    def run_status(self, run_id: str) -> str | None:
        """The status of run ``run_id`` in the run slot AS STORED, read fresh
        from the store, or None when the slot holds another run or none.
        Never the cancel reading :meth:`run` applies: whether a waiting run
        has ended, whether its held tools settle as cancelled and whether a
        settled step resumes are decided on this. Internal."""
        stored = self._ephemeral.get(self._ephemeral_key())
        run = stored.get("run") if isinstance(stored, dict) else None
        if not isinstance(run, dict) or run.get("id") != run_id:
            return None
        status = run.get("status")
        return status if isinstance(status, str) else None

    def _stored_run_tags(self, run_id: str) -> tuple[str | None, str | None]:
        """The parent and root run ids stored on run ``run_id``'s slot."""
        stored = self._ephemeral.get(self._ephemeral_key())
        run = stored.get("run") if isinstance(stored, dict) else None
        if not isinstance(run, dict) or run.get("id") != run_id:
            return None, None
        return _tag(run, "parent_run_id"), _tag(run, "root_run_id")

    def close_cancelled_awaiting(
        self, run_id: str, settle: Callable[[], None] | None = None
    ) -> bool | None:
        """End a run that waited on tools that outlast its turn and that a
        cancel reached, its own or its run tree's (G-391.6 A), in ONE section
        under the cancel lock, taken once and never again inside it: the
        STORED status is checked, ``settle`` settles its held calls, and only
        then is its end written ``cancelled``. So no reader finds the run
        ended with its calls unsettled, and the status moves from
        ``awaiting_tool`` to ``cancelled`` at most once.

        True for the caller whose write ended it and took the run's one
        announcement claim (:meth:`_claim_cancel_announcement`), which
        announces ``run.cancelled``; False when it had already ended
        cancelled, or when its own cancel already announced it; None, with
        nothing done, when it is not a waiting run a cancel reached. While another holder keeps the cancel lock past
        the wait this raises ``session_locked`` having written nothing. The
        end is marked settled by the cancel, so no later end of the run
        announces it again. Internal."""

        def close() -> bool | None:
            status = self.run_status(run_id)
            if status == "cancelled":
                return False
            if status != "awaiting_tool" or not self.cancel_requested_for(run_id):
                return None
            if settle is not None:
                settle()
            self._finish_run(
                run_id,
                "cancelled",
                {"failure": "cancelled", "finish_reason": "cancelled", _SETTLED_BY_CANCEL: True},
            )
            # Its one run.cancelled is claimed with its end: none when its own
            # cancel already announced it.
            return self._claim_cancel_announcement(run_id)

        return self._under_cancel_lock(close)

    def run_was_cancelled(self, run_id: str) -> bool:
        """Whether this run ended cancelled (G-285). Internal."""
        stored = self.state().get("run")
        run = self._with_cancel(stored) if isinstance(stored, dict) else None
        return (
            isinstance(run, dict) and run.get("id") == run_id and run.get("status") == "cancelled"
        )

    # -- cancel (G-285) -----------------------------------------------------

    def cancel(
        self,
        run_id: str,
        events: HarnessEvents | None = None,
        held_tools: HeldTools | None = None,
    ) -> CancelOutcome:
        """Ask this session's run to stop (G-285), from any process.

        The flag is DURABLE: written to the session's durable store, so the
        process running the run sees it at its next check even when the caller
        is a different process. The run checks it before every model step and
        immediately before every tool call. A tool call already executing is
        NOT interrupted: it finishes, its result is recorded, and the next step
        or tool is refused with ``Not run: the run was cancelled.``. The run
        then ends ``cancelled`` and never resumes. Cancelling a run stops the
        whole run tree it began in: its subagents, and the runs that tree
        resumes in other sessions.

        A run parked on a person (approvals nobody decided, or decided ones no
        resume has acted on yet) is settled at once: its approvals read
        ``cancelled`` (:meth:`approval_status`), deciding one is refused, and
        an empty-prompt resume of it is refused with ``run_cancelled``.

        ``run_id`` must be this session's run: its current run, or one of its
        last 20. Anything else is ``refused``, whatever session it belongs to,
        and nothing in a thread row or a tool result can make it this
        session's. ``events`` receives ``run.cancel_requested`` (and, for a
        parked run, ``run.cancelled``) once the flag is written;
        :meth:`AgentRuntime.cancel <prism_harness.AgentRuntime.cancel>` passes
        the runtime's own.

        WHO MAY CANCEL IS THE APPLICATION'S DECISION, as with approvals: the
        session is scoped to a participant, but "this user may stop THIS run"
        is a question only the host can answer. Authorize before calling.

        A run WAITING ON TOOLS THAT OUTLAST ITS TURN (``awaiting_tool``,
        G-391.6 A) is settled here too: its flag is written, its pending
        calls settle "Tool call was interrupted, it may have run" under the
        session lock, its held step is recorded and it ends ``cancelled``,
        never resuming; ``run.cancel_requested`` (``awaiting_tool``) first,
        ``run.cancelled`` last, announced by this cancel once it has tried
        to settle the calls, even when that settle is left for later (the
        settle that ends the run then announces nothing more). While another request
        holds the session lock, or when no runtime serves the session
        (``held_tools``, the runtime :meth:`AgentRuntime.cancel` passes), the
        flag stands and whoever reaches the run next (a completion, an expiry,
        a new request) settles it as cancelled first. A run that had already
        ENDED (failed or completed) while its step was held has only its held
        tools cancelled, decided under the session lock (``ok``, the run
        keeping its status; ``session_locked`` while another request holds
        it, with nothing written).
        """
        self._assert_writable()
        if not self._cancel_supported():
            return CancelOutcome.UNSUPPORTED
        if type(run_id) is not str or _RUN_ID.fullmatch(run_id) is None:
            return CancelOutcome.REFUSED
        if held_tools is None:
            source = self._offer_source
            if callable(getattr(source, "settle_cancelled_tools", None)) and callable(
                getattr(source, "cancel_held_tools", None)
            ):
                held_tools = source  # type: ignore[assignment]

        # Whether the run holds a step on tools that outlast its turn, read
        # without a lock: decided again under the session lock.
        record = self.pending_tool_record()
        holding = record is not None and record.get("run_id") == run_id and bool(record.get("held"))
        announced: list[RunCancelRequested | RunCancelled] = []
        # A waiting run's run.cancelled: announced after its calls settle,
        # whatever that settle does.
        last: list[RunCancelled] = []
        settle = [False]
        ended_holding = [False]

        def decide() -> CancelOutcome:
            # Read fresh: the run is written by whichever process executes it.
            self._cached_state = None
            state = self.state()
            run = self._current_run()
            if run is None:
                return CancelOutcome.NO_TURN
            if run.get("id") != run_id:
                history = state.get("run_history")
                return (
                    CancelOutcome.NOT_RUNNING
                    if isinstance(history, list) and run_id in history
                    else CancelOutcome.REFUSED
                )
            requested = self.cancel_requested_for(run_id)
            status = run.get("status")
            parked = self._parked_on(run_id)
            parent, root = _tag(run, "parent_run_id"), _tag(run, "root_run_id")
            if status == "running" and not parked:
                # Twice is harmless: the flag is already set, and the run
                # stops once. Only the first cancel announces it.
                if not requested:
                    self._record_cancel(run_id)
                    self._cancel_tree_of(run_id)
                    announced.append(
                        RunCancelRequested(
                            run_id=run_id,
                            session_key=self.key(),
                            parent_run_id=parent,
                            root_run_id=root,
                            harness_agent=self.agent,
                            state="running",
                            at=_now(),
                        )
                    )
                return CancelOutcome.OK
            if status == "awaiting_tool":
                # Waiting on tools that outlast its turn (G-391.6 A): no
                # process runs it, so it is settled after this lock. A repeat
                # cancel announces nothing, but finishes a settle an earlier
                # one could not make.
                settle[0] = True
                if requested:
                    return CancelOutcome.NOT_RUNNING
                self._record_cancel(run_id)
                self._cancel_tree_of(run_id)
                at = _now()
                announced.append(
                    RunCancelRequested(
                        run_id=run_id,
                        session_key=self.key(),
                        parent_run_id=parent,
                        root_run_id=root,
                        harness_agent=self.agent,
                        state="awaiting_tool",
                        at=at,
                    )
                )
                # Its one run.cancelled is announced by this cancel, as in
                # every port: the claim stops the settle that ends it from
                # announcing a second, and it is announced even when that
                # settle has to wait for a busy session. Claimed only when
                # this cancel has someone to tell; otherwise the settle that
                # ends the run claims and announces it.
                if events is not None and self._claim_cancel_announcement(run_id):
                    last.append(
                        RunCancelled(
                            run_id=run_id,
                            session_key=self.key(),
                            parent_run_id=parent,
                            root_run_id=root,
                            harness_agent=self.agent,
                            at=at,
                        )
                    )
                return CancelOutcome.OK
            if not requested and status in ("failed", "completed") and holding:
                # It ENDED while its step was held: only its held tools are
                # cancelled, decided again under the SESSION lock, where no
                # completion or new turn can interleave. Nothing is written
                # here.
                ended_holding[0] = True
                return CancelOutcome.NOT_RUNNING
            if requested or status == "cancelled" or not parked:
                return CancelOutcome.NOT_RUNNING
            # Parked on a person: no process is running it, so it is settled
            # here. Its approvals now read cancelled and cannot be decided,
            # an approved call no resume acted on included.
            self._record_cancel(run_id)
            self._cancel_tree_of(run_id)
            at = _now()
            # A parked run stays ``running`` in its slot in this port, so the
            # cancel writes its end, marked as announced here. Only into its
            # own slot: a runner start's provisional run beside it is left
            # alone (run() reads the parked run cancelled from its flag).
            stored = state.get("run")
            if isinstance(stored, dict) and stored.get("id") == run_id:
                self._finish_run(
                    run_id, "cancelled", {"failure": "cancelled", _SETTLED_BY_CANCEL: True}
                )
            announced.append(
                RunCancelRequested(
                    run_id=run_id,
                    session_key=self.key(),
                    parent_run_id=parent,
                    root_run_id=root,
                    harness_agent=self.agent,
                    state="parked",
                    at=at,
                )
            )
            announced.append(
                RunCancelled(
                    run_id=run_id,
                    session_key=self.key(),
                    parent_run_id=parent,
                    root_run_id=root,
                    harness_agent=self.agent,
                    at=at,
                )
            )
            return CancelOutcome.OK

        outcome = self._under_cancel_lock(decide)
        if ended_holding[0]:
            if held_tools is None:
                return outcome
            return (
                CancelOutcome.OK
                if held_tools.cancel_held_tools(self, run_id)
                else CancelOutcome.NOT_RUNNING
            )
        if events is not None:
            for event in announced:
                events.emit(event)
        try:
            if settle[0] and held_tools is not None:
                try:
                    held_tools.settle_cancelled_tools(self, run_id)
                except HarnessError as error:
                    # A busy session: the flag is durable, and the next
                    # completion, expiry or request settles the run first.
                    if error.code != "session_locked":
                        raise
        finally:
            # The request first, the cancellation last: whatever the settle
            # between them did.
            if events is not None:
                for ended in last:
                    events.emit(ended)
        return outcome

    def approval_status(self, approval_id: str) -> str:
        """Where an approval stands (G-285): ``pending``, ``approved``,
        ``denied``, ``cancelled`` (its run was cancelled before anyone decided,
        or it was approved and never started before a person cancelled its
        run), ``superseded`` (never decided and a later turn ended it, or
        decided and a runner start or a later step ended its call),
        ``interrupted`` (approved, started, and never given a result: it may
        have run, and never runs again) or ``unknown`` (this thread never
        issued it). An approval of a cancelled run never reads ``pending``."""
        rows, entries = self._read_thread().snapshot()
        asker = _asker(rows, approval_id)
        run_id = entries[asker].run_id if asker is not None else None
        if asker is None or not run_id:
            return "unknown"
        decision = _decision_for(rows, asker, approval_id)
        if decision is not None:
            if approval_id in ended_approval_ids(rows) | superseded_approval_ids(rows):
                return "superseded"
            if decision and is_tool_step(rows[asker]):
                running = in_progress_calls(rows, asker)
                if any(
                    index in running and started == approval_id
                    for index, started in started_calls(rows, asker).items()
                ):
                    return "interrupted"
            # Approved, never started, in a run a person then cancelled: it
            # never ran and now never will, so it is not ``approved``.
            if (
                decision
                and self.cancel_requested_for(run_id)
                and approval_id in _approved_awaiting(rows)
            ):
                return "cancelled"
            return "approved" if decision else "denied"
        if self.cancel_requested_for(run_id):
            return "cancelled"
        return "pending" if approval_id in pending_approval_ids(rows) else "superseded"

    def approval_run_cancelled(self, approval_id: str) -> bool:
        """Whether the run that asked for this approval was cancelled, or
        began in a run tree a person cancelled (G-285): a decision on it is
        refused. Internal."""
        rows, entries = self._read_thread().snapshot()
        asker = _asker(rows, approval_id)
        if asker is None:
            return False
        run_id = entries[asker].run_id
        return bool(run_id) and self.cancel_requested_for(str(run_id))

    def cancel_requested_for(self, run_id: str) -> bool:
        """Whether a person cancelled this run (G-285), read from the durable
        store every time: its own flag, or the run tree it began in, whichever
        session the cancel was made on. Internal: read by the runtime's cancel
        checks."""
        record = self._durable.get(self._cancel_key()) or {}
        runs = record.get("runs")
        if isinstance(runs, dict) and run_id in runs:
            return True
        tree = self._run_tree(run_id)
        return tree is not None and _tree_cancelled(self._durable, tree)

    def tree_cancelled(self, tree: Mapping[str, str]) -> bool:
        """Whether a person cancelled a run of this run tree (G-285), read
        from this session's durable store, where every tree's mark lives.
        Internal."""
        return _tree_cancelled(self._durable, tree)

    def resumes_cancelled_run(self, prompt: str) -> bool:
        """Whether an empty-prompt turn would continue a cancelled run
        (G-285): one parked on approvals of a cancelled run, or a current run
        a person cancelled, while it ran or by cancelling its run tree later.
        Such a turn is refused before anything begins: a cancelled run never
        resumes, and a new message is a new turn. Internal."""
        if prompt != "":
            return False
        rows, entries = self._read_thread().snapshot()
        at = requested_step(rows)
        run_id = entries[at].run_id if at is not None else None
        if run_id and self.cancel_requested_for(str(run_id)):
            return True
        # ONE rule for every cancelled run (R1'): an empty prompt continues
        # the current run, and a run a person cancelled is never continued.
        current = self._current_run()
        current_id = current.get("id") if current is not None else None
        return isinstance(current_id, str) and self.cancel_requested_for(current_id)

    def _parked_on(self, run_id: str) -> bool:
        """Whether the thread's paused step was asked by this run and is still
        waiting on a person: an approval nobody decided, or a decided one no
        resume has acted on (its call has no outcome). Both are a run waiting
        on a person: a cancel settles it, or the next empty-prompt turn would
        run an approved call of a run the person stopped."""
        rows, entries = self._read_thread().snapshot()
        at = requested_step(rows)
        if at is None or entries[at].run_id != run_id:
            return False
        return bool(pending_approval_ids(rows) or decided_unresolved_ids(rows))

    def _cancel_tree_of(self, run_id: str) -> None:
        """Mark the run tree a cancelled run began in (G-381), so the other
        runs of it, parked in other sessions or running in other processes,
        stop too. A run in the host's tree, or in none, marks nothing."""
        tree = self._run_tree(run_id)
        if tree is not None:
            _cancel_tree(self._durable, tree, _now())

    def _cancel_key(self) -> str:
        return f"{self.key()}:cancel"

    def _claim_cancel_announcement(self, run_id: str) -> bool:
        """Claim a cancelled waiting run's one ``run.cancelled``: True the
        first time for a run, False ever after. Durable, beside the cancel
        flags under a key of its own (``<sessionKey>:cancel-announced`` =
        ``{"runs": {"<runId>": "<iso8601>"}}``, the record every port keeps)
        and bounded like them. Called under the cancel lock."""
        key = f"{self.key()}:cancel-announced"
        record = self._durable.get(key) or {}
        stored = record.get("runs")
        runs = dict(stored) if isinstance(stored, dict) else {}
        if run_id in runs:
            return False
        runs[run_id] = _now()
        self._durable.put(key, {"runs": dict(list(runs.items())[-RUN_HISTORY:])})
        return True

    def _record_cancel(self, run_id: str) -> None:
        record = self._durable.get(self._cancel_key()) or {}
        stored = record.get("runs")
        runs = dict(stored) if isinstance(stored, dict) else {}
        runs.pop(run_id, None)
        runs[run_id] = _now()
        # Bounded: the newest flags are the ones a run or an approval can
        # still ask about.
        self._durable.put(self._cancel_key(), {"runs": dict(list(runs.items())[-RUN_HISTORY:])})

    def _cancel_supported(self) -> bool:
        """Whether the cancel lock is seen by every process these stores are
        shared with: the lock store's lock scope covers the sharing scope of
        both the ephemeral store (the run) and the durable store (the flag).
        A process-local lock over a host-shared store cannot serialise a
        cancel with a run in another process."""
        try:
            lock = store_lock_rank(self._lock_store)
        except IndexLockScopeUnsupported:
            return False
        for store in (self._ephemeral, self._durable):
            sharing = getattr(store, "sharing_scope", None)
            scope = sharing() if callable(sharing) else None
            if not isinstance(scope, str) or scope not in _SCOPE_RANKS:
                return False
            if _SCOPE_RANKS[scope] > lock:
                return False
        return True

    def _under_cancel_lock(self, work: Callable[[], R]) -> R:
        """Run a cancel decision, or a run's end, under this session's cancel
        lock, so a cancel racing a run's last step cannot both return ``ok``
        and leave the run ``completed``: whichever takes the lock second sees
        the other. Its own key, never the session lock, which a running run
        may hold; the order is always session lock, then cancel lock."""
        if not self._cancel_supported():
            return work()
        return self._lock_store.with_lock(f"{self.key()}:cancel-lock", work, 10, 10)

    @contextmanager
    def run_lease(
        self, ttl_seconds: float, new_message: bool = False, exclusive: bool = False
    ) -> Iterator[None]:
        """Hold this session's RUN LEASE for a live turn (G-387 round 18,
        A10): ``<sessionKey>:lease`` = ``{"token", "run_id", "holder",
        "expires_at"}`` in the lock store, the key the G-414 fence and the
        G-391.5 reaper use. Taken in one short store lock, renewed before
        each model step and tool (:func:`renew_turn_leases`), and dropped at
        the turn's end; a turn that died leaves it to lapse at
        ``expires_at``.

        Another run's UNEXPIRED lease refuses a resume (``new_message``
        false) with ``run_live`` before it writes anything: a resume never
        answers a step whose run is still running. A NEW MESSAGE is not
        refused (it never waits on a running call, G-387 round 15): it runs
        beside the live run, holding no lease, and its write is refused
        ``run_live`` only if it would deny a call of the live run's step
        (:data:`~prism_harness.thread._CONCURRENT`). A nested turn on the same
        session in this context (a tool's own send) shares the outer turn's
        lease. Every write the runtime makes as its own while the lease is
        held is fenced by it."""
        held = _TURN_LEASES.get()
        if self.key() in held:
            yield
            return
        lease = _TurnLease(
            self, secrets.token_hex(16), max(1, int(ttl_seconds)), exclusive=exclusive
        )
        store = self._lock_store
        key = f"{self.key()}:lease"
        beside: list[bool] = []
        prior: list[object] = []

        def take() -> None:
            current = store.get(key)
            if _live_lease(current):
                # An ``exclusive`` lease (the resume of a settled step) takes
                # no new message beside it either.
                if not new_message or (
                    isinstance(current, dict) and current.get("exclusive") is True
                ):
                    raise HarnessError.run_live()
                # A new message beside a live lease is registered while it
                # runs, in the same locked step that let it in.
                self._put_beside(lease.token, _beside_expiry(lease))
                beside.append(True)
                return
            # The resume of a settled step never takes the session while a
            # turn let in beside another's lease is still in flight.
            if exclusive and _live_beside(store.get(f"{key}:beside")):
                raise HarnessError.run_live()
            prior.append(current)
            store.put(key, _lease_record(lease))

        store.with_lock(key, take, 10, 5)
        thread_key = f"{self.key()}:thread"
        if beside:
            concurrent = _CONCURRENT.set({**_CONCURRENT.get(), thread_key: True})
            registered = _BESIDE_TURNS.set({**_BESIDE_TURNS.get(), self.key(): lease})
            try:
                yield
            finally:
                _BESIDE_TURNS.reset(registered)
                _CONCURRENT.reset(concurrent)
                try:
                    store.with_lock(key, lambda: self._put_beside(lease.token, None), 10, 5)
                except Exception:  # noqa: BLE001 - it lapses at its expiry anyway
                    logging.getLogger(__name__).warning(
                        "A turn's beside registration could not be released; it lapses at its "
                        "expiry."
                    )
            return

        def ours() -> bool:
            current = store.get(key)
            return isinstance(current, dict) and current.get("token") == lease.token

        wrote: list[bool] = []

        def fenced(write: Callable[[], Any], thread: bool) -> Any:
            # Every write the runtime makes as this turn's own, run under the
            # lease key's lock with the check that the lease is still ours
            # (G-472 W2b): no worker can take it between the two.
            def checked() -> Any:
                if thread:
                    wrote.append(True)
                if not ours():
                    raise HarnessError.session_lock_lost()
                # The store re-checks ``ours`` in its own write step.
                return _under_lease(ours, write)

            return store.with_lock(key, checked, 10, 5)

        def fence(write: Callable[[], Any]) -> Any:
            return fenced(write, True)

        def state_fence(write: Callable[[], Any]) -> Any:
            # The run state: fenced the same way, but not a write of the
            # turn's thread (a resume that wrote no row still hands the
            # lease back as it found it).
            return fenced(write, False)

        leases = _TURN_LEASES.set({**held, self.key(): lease})
        fences = _LEASES.set(
            {**_LEASES.get(), thread_key: fence, f"{self.key()}:state": state_fence}
        )
        try:
            yield
        finally:
            _LEASES.reset(fences)
            _TURN_LEASES.reset(leases)

            def drop() -> None:
                if not ours():
                    return
                # A turn that wrote nothing (refused before its first write)
                # leaves the lock store exactly as it found it.
                before = prior[0] if prior else None
                if not wrote and isinstance(before, dict):
                    store.put(key, before)
                else:
                    store.forget(key)

            try:
                store.with_lock(key, drop, 10, 5)
            except Exception:  # noqa: BLE001 - it lapses at expires_at anyway
                logging.getLogger(__name__).warning(
                    "A run lease could not be released; it lapses at its expiry."
                )

    def _put_beside(self, token: str, expires_at: int | None) -> None:
        """Under the lease key's lock: register (or, with None, release) a
        turn running beside another's lease. Expired entries are dropped."""
        store = self._lock_store
        beside_key = f"{self.key()}:lease:beside"
        stored = store.get(beside_key)
        turns = stored.get("turns") if isinstance(stored, dict) else None
        now = lease_now()
        kept = {
            entry: at
            for entry, at in (turns.items() if isinstance(turns, dict) else [])
            if isinstance(entry, str) and _live_lease({"expires_at": at}) and entry != token
        }
        if expires_at is not None and expires_at > now:
            kept[token] = expires_at
        if kept:
            store.put(beside_key, {"turns": kept})
        else:
            store.forget(beside_key)

    def _renew_beside(self, lease: _TurnLease) -> None:
        def renew() -> None:
            stored = self._lock_store.get(f"{self.key()}:lease:beside")
            turns = stored.get("turns") if isinstance(stored, dict) else None
            if isinstance(turns, dict) and lease.token in turns:
                self._put_beside(lease.token, _beside_expiry(lease))

        self._lock_store.with_lock(f"{self.key()}:lease", renew, 10, 5)

    def _renew_run_lease(self, lease: _TurnLease) -> None:
        store = self._lock_store
        key = f"{self.key()}:lease"

        def renew() -> None:
            current = store.get(key)
            if isinstance(current, dict) and current.get("token") == lease.token:
                store.put(key, _lease_record(lease))

        store.with_lock(key, renew, 10, 5)

    def await_tool(self, run_id: str, tool_calls: Sequence[str] = ()) -> bool:
        """The run parked on tools that outlast its turn (G-391.6 A): status
        ``awaiting_tool``. Not ``running``, so no reaper takes it for a dead
        run. Written under the cancel lock, through the run's fence: False,
        with nothing written, when a cancel reached the run first (it then
        ends cancelled instead). Internal."""

        def write() -> bool:
            if self.cancel_requested_for(run_id):
                return False
            self._finish_run(
                run_id,
                "awaiting_tool",
                {"finish_reason": "awaiting_tool", "tool_calls": list(tool_calls)},
            )
            return True

        return self._under_cancel_lock(write)

    def mark_held_cancelled(self, run_id: str) -> Session:
        """Internal, under the session lock: the held tools of run ``run_id``,
        which had already ended, were cancelled (G-391.6 F3 ruling). Kept
        outside the run row, so a run begun meanwhile is never overwritten
        (r4): one durable key per run (``<session>:held-cancel:<run_id>``)
        and the session's index of them (``<session>:held-cancel``), bounded
        to the last :data:`HELD_CANCEL_RUNS` runs as the reference bounds it
        to its run history; a mark that falls out is removed. The index is
        only ever written here, under the lock. :meth:`run` reads the mark as
        ``held_cancelled``, and only for the run it was written for (its
        ``started_at``), so a run id begun again never inherits it even when
        the clearing write never landed."""
        self._assert_writable()
        runs = [known for known in self._held_cancel_index() if known != run_id]
        runs.append(run_id)
        kept = runs[-HELD_CANCEL_RUNS:]
        stored = self._ephemeral.get(self._ephemeral_key())
        current = stored.get("run") if isinstance(stored, dict) else None
        started = (
            current.get("started_at")
            if isinstance(current, dict) and current.get("id") == run_id
            else None
        )

        def write() -> None:
            # FENCED like every write the run's session makes: a lease lost
            # meanwhile writes no mark.
            for dropped in runs[:-HELD_CANCEL_RUNS]:
                self._forget_fenced(self._held_cancel_key(dropped))
            _put_fenced(
                self._durable,
                self._held_cancel_key(run_id),
                {"run_id": run_id, "started_at": started, "held_cancelled": True},
            )
            _put_fenced(self._durable, self._held_cancel_index_key(), {"runs": kept})

        self._fenced(write)
        return self

    def _forget_held_cancel(self, run_id: str) -> None:
        """A run id begun again never inherits the mark of an earlier run.
        Reached only from writers that assert writability first
        (:meth:`begin_run`, :meth:`confirm_child_start`). One
        delete of that run's own key, never a read-modify-write of the index,
        so it needs no lock and can lose no other run's mark; a stale index
        entry is harmless (pruning it forgets a key already gone). Fenced."""
        self._fenced(lambda: self._forget_fenced(self._held_cancel_key(run_id)))

    def _fenced(self, write: Callable[[], R]) -> R:
        """Run a durable write through the fence of the lease this context
        holds on the session (its run lease, or its lock's), as run state
        writes are: a lease lost meanwhile writes nothing and raises
        ``session_lock_lost``. Without one, the write runs as is."""
        fence = _LEASES.get().get(f"{self.key()}:state")
        if fence is None:
            return write()
        result: R = fence(write)
        return result

    def _forget_fenced(self, key: str) -> None:
        """``forget``, inside a fence only while its lease is still ours."""
        lease = _WRITE_LEASE.get()
        if lease is not None and not lease():
            raise HarnessError.session_lock_lost()
        self._durable.forget(key)

    def _held_cancel_key(self, run_id: str) -> str:
        return f"{self.key()}:held-cancel:{run_id}"

    def _held_cancel_index_key(self) -> str:
        return f"{self.key()}:held-cancel"

    def _held_cancel_index(self) -> list[str]:
        stored = self._durable.get(self._held_cancel_index_key())
        runs = stored.get("runs") if isinstance(stored, dict) else None
        return [run for run in runs if isinstance(run, str)] if isinstance(runs, list) else []

    def _with_held_cancel(self, run: dict[str, Any]) -> dict[str, Any]:
        """The run as read, with ``held_cancelled`` from its own key. Read only
        for a run that ended (the one case it can be set)."""
        run_id = run.get("id")
        if run.get("status") not in ("failed", "completed") or not isinstance(run_id, str):
            return run
        mark = self._durable.get(self._held_cancel_key(run_id))
        if (
            isinstance(mark, dict)
            and mark.get("run_id") == run_id
            and mark.get("started_at") == run.get("started_at")
            and mark.get("held_cancelled") is True
        ):
            return {**run, "held_cancelled": True}
        return run

    # -- tools that outlast their turn (G-391.6 A) ----------------------------

    def pending_tools(self) -> list[dict[str, Any]]:
        """The calls this session's turn is waiting on: ``tool_call_id``,
        ``tool_name``, ``deadline_at``, ``handle``, ``status``. Never a
        capability and never its hash."""
        return pending_view(self.pending_tool_record())

    def pending_tool_record(self) -> dict[str, Any] | None:
        """Internal: the durable record at ``<sessionKey>:pending-tools``."""
        record = self._durable.get(self.key() + RECORD_SUFFIX)
        return record if isinstance(record, dict) and record else None

    def put_pending_tool_record(self, record: dict[str, Any] | None) -> None:
        """Internal: write (or, with None, remove) the pending-tool record.
        FENCED by the lease this context holds on the session: a run that
        lost its session writes no record."""
        self._assert_writable()
        key = self.key() + RECORD_SUFFIX

        def write() -> None:
            if record is None:
                self._forget_fenced(key)
            else:
                _put_fenced(self._durable, key, record)

        self._fenced(write)

    def lock(
        self,
        callback: Callable[[Session], R],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> R:
        """Run something that MUST NOT HAPPEN TWICE.

        Two workers can hold the same session at the same moment: a queued job
        finishing a run while the user sends another message is ordinary.
        Advance a run inside this, not outside it.
        """

        self._assert_writable()

        lease_key = f"{self.key()}:lease"
        token = secrets.token_hex(16)

        def run_it() -> R:
            # Re-read inside the lock. State written by whoever held it before
            # us is otherwise invisible to this instance, and acting on a stale
            # read is the thing the lock exists to prevent.
            self._cached_state = None
            # THE LEASE (G-387 round 18, A1/G-414): this holder's token, written
            # before anything is read. A lock driver whose lease lapses (a call
            # outliving ttl_seconds) lets another worker in; its token replaces
            # this one, and every write the runtime makes as its own under this
            # lock then finds it gone and stores nothing.
            #
            # A live turn's RUN lease (A10) is never replaced here: inside
            # that turn its own token stays the fence; for anyone else (a
            # host's decision while the run runs) it is left standing, and
            # what would act on the run's step refuses ``run_live`` itself.
            mine = _TURN_LEASES.get().get(self.key())

            def claim() -> str | None:
                # Under the lease key's lock, as every lease write is (G-472
                # W2b): read and claim as one step.
                current = self._lock_store.get(lease_key)
                if mine is not None:
                    # Inside this session's own live turn its run lease is
                    # the fence, ALWAYS: a lease another worker took is never
                    # claimed back here, so every write this section makes
                    # then finds it gone and stores nothing.
                    return mine.token
                if _live_lease(current):
                    return None
                self._lock_store.put(lease_key, {"token": token})
                return token

            fence = self._lock_store.with_lock(lease_key, claim, 10, 5)

            def still_held() -> bool:
                now = self._lock_store.get(lease_key)
                return isinstance(now, dict) and now.get("token") == fence

            def held(write: Callable[[], Any]) -> Any:
                def checked() -> Any:
                    if not still_held():
                        raise HarnessError.session_lock_lost()
                    # The store re-checks the lease in its own write step.
                    return _under_lease(still_held, write)

                return self._lock_store.with_lock(lease_key, checked, 10, 5)

            entered = _LEASES.set(
                {
                    **_LEASES.get(),
                    **(
                        {f"{self.key()}:thread": held, f"{self.key()}:state": held}
                        if fence is not None
                        else {}
                    ),
                }
            )
            try:
                return callback(self)
            finally:
                _LEASES.reset(entered)

        return self._lock_store.with_lock(self.key(), run_it, ttl_seconds, wait_seconds)

    # -- internals ----------------------------------------------------------

    def resolve_read_only(self, mode: str, resolve: Callable[[Session], R]) -> R:
        """Refuse logical mutations; ordinary get() retains expired-entry cleanup."""
        view = copy(self)
        view._cached_state = None
        view._resolution_only, view._resolved_mode = True, mode
        try:
            return resolve(view)
        finally:
            view._resolution_only, view._cached_state = False, None

    def _assert_writable(self) -> None:
        if self._resolution_only:
            raise ValueError("Harness tool resolution is read-only.")

    def _ephemeral_key(self) -> str:
        return f"{self.key()}:ephemeral"

    def _durable_key(self) -> str:
        return f"{self.key()}:durable"

    def _read_str(self, key: str) -> str | None:
        value = self.state().get(key)
        return value if isinstance(value, str) else None

    def _write(self, key: str, value: Any) -> Session:
        self._assert_writable()
        return self._update_state(lambda state: {**state, key: value})

    def _update_state(self, change: Callable[[dict[str, Any]], dict[str, Any]]) -> Session:
        """Change the ephemeral half from what is STORED NOW, never from this
        instance's cached copy, in one step under its own lock (G-387 round
        18, G-472 W2a): a value another worker wrote meanwhile (the model,
        the mode) is never written back over with an older one."""
        key = self._ephemeral_key()

        def write() -> dict[str, Any]:
            stored = self._ephemeral.get(key)
            state = change(dict(stored) if isinstance(stored, dict) else {})
            _put_fenced(self._ephemeral, key, state, self._ttl_seconds)
            return state

        # FENCED like the thread (the review's run-state shape): while this
        # context holds the session's run lease or its lock's lease, the write
        # lands only if that lease is still ours, checked under the lease
        # key's lock in the same step. A turn that lost the session (another
        # worker took it) writes no run state, its failure path included:
        # ``session_lock_lost``, and nothing is written.
        fence = _LEASES.get().get(f"{self.key()}:state")

        def locked() -> dict[str, Any]:
            written: dict[str, Any] = self._lock_store.with_lock(f"{key}:write", write, 10, 5)
            return written

        if fence is None:
            self._cached_state = locked()
        else:
            self._cached_state = None
            self._cached_state = fence(locked)
        return self

    def _write_capabilities(self, mutate: Callable[[dict[str, Any]], dict[str, Any]]) -> Session:
        self._assert_writable()
        stored = self._durable.get(self._durable_key()) or {}
        capabilities = stored.get("capabilities")
        current = capabilities if isinstance(capabilities, dict) else {}
        self._durable.put(self._durable_key(), {**stored, "capabilities": mutate(current)})
        return self

    def _finish_run(self, run_id: str, status: str, extra: dict[str, Any]) -> Session:
        """The run's outcome, applied to the run AS STORED at the write, under
        the state lock (and the run lease's fence, when this context holds
        one): a field another worker wrote on the run since this worker read
        it is kept, never overwritten from a cached copy."""
        finished_at = datetime.now(timezone.utc).isoformat()

        def finished(state: dict[str, Any]) -> dict[str, Any]:
            current = self._run_of(state)
            raw = state.get("run")
            if (
                current is None
                and isinstance(raw, dict)
                and raw.get("id") == run_id
                and _PROVISIONAL in raw
            ):
                # An unconfirmed runner start that replaced no readable run
                # (G-387 round 10): its outcome is written WITH its mark, so
                # it stays absent and never becomes the session's current run.
                return {
                    **state,
                    "run": {**raw, "status": status, "finished_at": finished_at, **extra},
                }

            # A run that is not the one in flight does not overwrite it. A
            # late worker reporting on a superseded run would otherwise mark
            # the live one finished.
            if current is not None and current.get("id") != run_id:
                return state

            return {
                **state,
                "run": {
                    **(current or {"id": run_id}),
                    "id": run_id,
                    "status": status,
                    "finished_at": finished_at,
                    **extra,
                },
            }

        return self._update_state(finished)


#: The runner start whose own run is in progress in this context, with the
#: lineage of the Session object it uses (G-387 round 11). An entry point that
#: is not that run (a turn, a decision) clears it for its own duration.
_OWN_START: ContextVar[tuple[str, str] | None] = ContextVar("prism_harness_own_start", default=None)


def _nothing_entered() -> None:
    """The leave of an own-run view that was never entered."""


@contextmanager
def outside_any_start() -> Iterator[None]:
    """An entry point that is not a runner start's own run: a host turn, a
    resume, a decision. Every reader in it keeps the provisional rule, even
    on the Session object a start's run is using (G-387 round 11).

    Internal: entered by the runtime."""
    token = _OWN_START.set(None)
    try:
        yield
    finally:
        _OWN_START.reset(token)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tag(run: Mapping[str, Any], key: str) -> str | None:
    value = run.get(key)
    return value if isinstance(value, str) else None


def _tree_cancel_key(tree: Mapping[str, str]) -> str:
    return f"{tree['session']}:run-tree:{tree['run']}:cancelled"


def _tree_cancelled(store: SessionStore, tree: Mapping[str, str]) -> bool:
    """Whether a person cancelled a run of this run tree (G-285)."""
    return isinstance(store.get(_tree_cancel_key(tree)), dict)


def _cancel_tree(store: SessionStore, tree: Mapping[str, str], at: str) -> None:
    """Mark a run tree cancelled (G-285): every run of it stops, the ones
    parked on a person in other sessions included. Kept apart from the tree's
    budget record, durable, and never evicted, so a child answered long after
    the cancel still reads it."""
    store.put(_tree_cancel_key(tree), {"at": at})


def _asker(rows: Sequence[Mapping[str, Any]], approval_id: str) -> int | None:
    """The index of the assistant row that FIRST asked for an approval id, or
    None when no row of the thread issued it."""
    if not isinstance(approval_id, str) or approval_id == "":
        return None
    for index, row in enumerate(rows):
        if row.get("type") != "assistant":
            continue
        requests = row.get("tool_approval_requests")
        if isinstance(requests, list) and any(
            isinstance(request, dict) and request.get("approval_id") == approval_id
            for request in requests
        ):
            return index
    return None


def _decision_for(rows: Sequence[Mapping[str, Any]], asker: int, approval_id: str) -> bool | None:
    """The decision that stands for an approval id, recorded after the row
    that asked for it: the first one, unless a later one denies an approve
    (ANY DENY IS FINAL, G-401). None when nobody decided."""
    if asker == last_tool_step(rows):
        found = first_decisions(rows).get(approval_id)
        return None if found is None else found.get("approved") is True
    decided: bool | None = None
    for row in rows[asker + 1 :]:
        kind = row.get("type")
        if kind == "tool_result":
            responses = row.get("tool_approval_responses")
        elif kind == "tool_approval_response":
            responses = [row]
        else:
            continue
        for response in responses if isinstance(responses, list) else []:
            if isinstance(response, dict) and response.get("approval_id") == approval_id:
                approved = response.get("approved") is True
                decided = approved if decided is None else (decided and approved)
    return decided


def _approved_awaiting(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """The approvals of the paused step that stand APPROVED and whose call
    has no outcome and was never started: approvals no run has acted on."""
    decisions = first_decisions(rows)
    return {
        approval
        for approval in decided_unresolved_ids(rows)
        if decisions.get(approval, {}).get("approved") is True
    }


def _refs_pair(value: object) -> dict[str, dict[str, str] | None]:
    """Saved run tree and plan budget refs, normalised: none for anything else."""
    refs = value if isinstance(value, dict) else {}
    return {
        "tree": _stored_pair(refs.get("tree"), "session", "run"),
        "plan_ledger": _stored_pair(refs.get("plan_ledger"), "session", "plan"),
    }


def _stored_pair(value: object, first: str, second: str) -> dict[str, str] | None:
    """A saved run tree or plan budget reference; None when absent or malformed."""
    if not isinstance(value, dict):
        return None
    a, b = value.get(first), value.get(second)
    return {first: a, second: b} if isinstance(a, str) and a and isinstance(b, str) and b else None


_MAX_SAFE_INTEGER = 2**53 - 1

#: The held-cancel marks kept per session (the reference bounds them to its
#: RUN_HISTORY, 20).
HELD_CANCEL_RUNS = 20

#: The mark a runner start puts on everything it writes before its task row
#: (G-387 round 9): the start's run id. Absent to every reader until that run's
#: task row is in the thread.
_PROVISIONAL = "provisional"

#: Beside a provisional run state: the run it replaced, read meanwhile.
_PREVIOUS = "previous"

#: Beside a provisional child record: the run tree and plan budget refs it
#: replaced that were CONFIRMED, read meanwhile (G-387 round 10).
_CONFIRMED_REFS = "confirmed_refs"

#: Beside a mode a runner start wrote: its run id, and the mode a reader saw
#: before it, read until the task row exists (G-387 round 10).
_MODE_PROVISIONAL = "mode_provisional"
_MODE_PRIOR = "mode_prior"

#: The code a runner start is refused with when a turn on the child still
#: holds steps from its delegation count.
CHILD_TURN_LIVE = "child_turn_live"


def _whole(value: object) -> bool:
    return type(value) is int and 0 <= value <= _MAX_SAFE_INTEGER


def _child_steps(value: object) -> dict[str, Any] | None:
    """A child's durable step count as the harness writes it, copied, or None
    for anything else: missing, or any field (``steps``, the ``holds`` and
    ``charged`` containers, every hold's ``steps`` and ``at``, every charge)
    that is not a whole number from 0 to 2^53-1."""
    if not isinstance(value, dict) or not _whole(value.get("steps")):
        return None
    holds, charged = value.get("holds"), value.get("charged")
    if not isinstance(holds, dict) or not isinstance(charged, dict):
        return None
    copied: dict[str, dict[str, int]] = {}
    for hold_id, hold in holds.items():
        if (
            not isinstance(hold_id, str)
            or not isinstance(hold, dict)
            or not _whole(hold.get("steps"))
            or not _whole(hold.get("at"))
        ):
            return None
        copied[hold_id] = {"steps": hold["steps"], "at": hold["at"]}
    charges: dict[str, int] = {}
    for hold_id, steps in charged.items():
        if not isinstance(hold_id, str) or not _whole(steps):
            return None
        charges[hold_id] = steps
    return {"steps": value["steps"], "holds": copied, "charged": charges}
