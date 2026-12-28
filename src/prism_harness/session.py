"""One participant's live runtime, reconstructed per turn."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypeVar

from prism_harness.address import ParticipantRef, SessionAddress
from prism_harness.address_index import IndexedSessionStore, StoreAddressIndex, store_lock_rank
from prism_harness.errors import HarnessError
from prism_harness.stores.base import SessionStore
from prism_harness.tasks import DEFAULT_LEASE_SECONDS, StoreTaskSource
from prism_harness.thread import Thread

__all__ = ["Participant", "Session"]

R = TypeVar("R")


@dataclass(frozen=True)
class Participant:
    """Who a session belongs to.

    A TYPE and an ID, not just an id: one application holds users and teams and
    bots, and ``7`` means a different participant in each. The reference gets
    the same pair from Eloquent's morph class and primary key.
    """

    type: str
    id: str | int


class Session:
    """RESOLVED, NEVER HELD.

    Nothing survives in memory between turns, so a fresh worker resolving the
    same address has to see the same active mode, the same model and the same
    conversation as whatever set them. Everything here reads through a store for
    that reason, rather than being an attribute that happens to be populated.

    State is split deliberately:

    - model, provider and run bookkeeping are EPHEMERAL. Lose them and the next
      turn falls back to a default, which is a shrug.
    - the thread, stored capabilities and a copy of the mode are DURABLE. The
      mode decides which tools run and who is asked, so it never falls back.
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
        self._cached_state: dict[str, Any] | None = None
        self._resolution_only = False
        self._resolved_mode: str | None = None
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
        if self._resolved_mode is not None:
            return self._resolved_mode
        return self._stored_mode()

    def _stored_mode(self) -> str | None:
        """The mode as it is stored now, whatever this session read before."""
        return self._read_mode(self._ephemeral.get(self._ephemeral_key()) or {})[0]

    def _read_mode(self, state: dict[str, Any]) -> tuple[str | None, bool]:
        """The mode that counts, and whether only the short-lived ``state`` says so. The one
        place that chooses between the two copies: the start of a run and the looks
        before each call all come here.

        ``using_mode()`` writes ``mode_kept`` beside the short-lived mode. A mode without
        it, or with another one, was set by an earlier version, which knows no kept copy,
        and counts. Otherwise the kept copy does: another process may have switched it. A
        damaged one is refused until the mode is set again or forgotten.
        """
        mode = state.get("mode")
        known = mode if isinstance(mode, str) else None
        if known is not None and state.get("mode_kept") != known:
            return known, True
        kept = self._durable.get(self._mode_key())
        if kept is None:
            # Lost, or a store that does not keep it: forget() leaves a mark.
            return known, known is not None
        mode = kept.get("mode")
        if mode is None and kept.get("forgotten") is True:
            return None, False
        if not isinstance(mode, str):
            raise HarnessError.mode_not_configured(str(mode))
        return mode, False

    def using_mode(self, mode: str) -> Session:
        """Lasts until it is switched or forgotten. When one of its two copies
        cannot be written, the error is raised."""
        self._assert_writable()
        return self._durable.with_lock(
            self._mode_key(),
            lambda: self._keep_mode(mode)._change_locked(
                lambda _: {"mode": mode, "mode_kept": mode}
            ),
        )

    def _keep_mode(self, mode: str | None) -> Session:
        if mode is not None:
            self._durable.put(self._mode_key(), {"mode": mode})
        return self

    def _keep_stored_mode(self) -> None:
        """Copies a mode only the short-lived state has. It is read again under the
        lock, so a switch made meanwhile stands. A kept mode that counts is not written."""

        def copy_it(state: dict[str, Any]) -> dict[str, Any]:
            mode, alone = self._read_mode(state)
            if not alone:
                return {}
            self._keep_mode(mode)
            return {"mode_kept": mode}

        if self._read_mode(self._ephemeral.get(self._ephemeral_key()) or {})[1]:
            self._change(copy_it)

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
        """Drop the ephemeral half and the mode. THE CONVERSATION IS UNTOUCHED."""
        self._assert_writable()

        def drop() -> None:
            # A mark, because another process may still hold the mode in its short-lived
            # state, and an entry that is only gone does not say that it was forgotten.
            self._durable.put(self._mode_key(), {"mode": None, "forgotten": True})
            self._ephemeral.forget(self._ephemeral_key())

        self._durable.with_lock(self._mode_key(), drop)
        self._cached_state = None
        return self

    # -- the durable half --------------------------------------------------

    def thread(self) -> Thread:
        self._assert_writable()
        store = (
            IndexedSessionStore(
                self._raw_durable, self._address_index, self.address, "durable", "thread"
            )
            if self._address_index is not None
            else self._durable
        )
        return Thread(store, f"{self.key()}:thread")

    def find_thread(self) -> Thread | None:
        thread = self.thread()
        return thread if thread.exists() else None

    def tasks(self, lease_seconds: float = DEFAULT_LEASE_SECONDS) -> StoreTaskSource:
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
        self._assert_writable()
        store = (
            IndexedSessionStore(
                self._raw_durable, self._address_index, self.address, "durable", "tasks"
            )
            if self._address_index is not None
            else self._durable
        )
        return StoreTaskSource(store, f"{self.key()}:tasks", lease_seconds=lease_seconds)

    def capability(self, name: str) -> dict[str, Any] | None:
        stored = self._durable.get(self._durable_key()) or {}
        capabilities = stored.get("capabilities")
        capability = capabilities.get(name) if isinstance(capabilities, dict) else None
        return (
            (deepcopy(capability) if self._resolution_only else capability)
            if isinstance(capability, dict)
            else None
        )

    def using_capability(self, name: str, state: dict[str, Any]) -> Session:
        return self._write_capabilities(lambda capabilities: {**capabilities, name: state})

    def forget_capability(self, name: str) -> Session:
        return self._write_capabilities(
            lambda capabilities: {k: v for k, v in capabilities.items() if k != name}
        )

    # -- runs ---------------------------------------------------------------

    def run(self) -> dict[str, Any] | None:
        run = self.state().get("run")
        return run if isinstance(run, dict) and isinstance(run.get("id"), str) else None

    def begin_run(self, run_id: str, mode: str, provider: str, model: str) -> Session:
        return self._write(
            "run",
            {
                "id": run_id,
                "status": "running",
                "mode": mode,
                "provider": provider,
                "model": model,
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        )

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
        return self._finish_run(
            run_id, "completed", {"finish_reason": finish_reason, "tool_calls": list(tool_calls)}
        )

    def fail_run(self, run_id: str, failure: str) -> Session:
        return self._finish_run(run_id, "failed", {"failure": failure})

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

        def run_it() -> R:
            # Re-read inside the lock. State written by whoever held it before
            # us is otherwise invisible to this instance, and acting on a stale
            # read is the thing the lock exists to prevent.
            self._cached_state = None
            return callback(self)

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

    def _mode_key(self) -> str:
        return f"{self.key()}:mode"

    def _durable_key(self) -> str:
        return f"{self.key()}:durable"

    def _read_str(self, key: str) -> str | None:
        value = self.state().get(key)
        return value if isinstance(value, str) else None

    def _write(self, key: str, value: Any) -> Session:
        return self._change(lambda _: {key: value})

    def _change(self, change: Callable[[dict[str, Any]], dict[str, Any]]) -> Session:
        """Every write of the ephemeral half but a switch of the mode, which holds
        this lock already. A switch comes before the read or after the write."""
        self._assert_writable()
        return self._durable.with_lock(self._mode_key(), lambda: self._change_locked(change))

    def _change_locked(self, change: Callable[[dict[str, Any]], dict[str, Any]]) -> Session:
        # Only the changed fields, on top of the state as it is stored now. Another
        # worker or a tool may have changed the other fields since this session
        # read them, so they are never written back from its own copy.
        state = self._ephemeral.get(self._ephemeral_key()) or {}
        changed = change(state)
        if changed:
            state = {**state, **changed}
            self._ephemeral.put(self._ephemeral_key(), state, self._ttl_seconds)
        self._cached_state = state
        return self

    def _write_capabilities(self, mutate: Callable[[dict[str, Any]], dict[str, Any]]) -> Session:
        self._assert_writable()

        def change() -> None:
            stored = self._durable.get(self._durable_key()) or {}
            capabilities = stored.get("capabilities")
            current = capabilities if isinstance(capabilities, dict) else {}
            self._durable.put(self._durable_key(), {**stored, "capabilities": mutate(current)})

        self._durable.with_lock(self._durable_key(), change)
        return self

    def _finish_run(self, run_id: str, status: str, extra: dict[str, Any]) -> Session:
        def finish(state: dict[str, Any]) -> dict[str, Any]:
            run = state.get("run")
            current = run if isinstance(run, dict) and isinstance(run.get("id"), str) else {}

            # A run that is not the one in flight does not overwrite it. A late
            # worker reporting on a superseded run would otherwise mark the live one
            # finished.
            if current.get("id", run_id) != run_id:
                return {}

            finished_at = datetime.now(timezone.utc).isoformat()
            ended = {"id": run_id, "status": status, "finished_at": finished_at, **extra}
            return {"run": {**current, **ended}}

        return self._change(finish)
