"""The run reaper (G-391.5), the reference's shape (sandbox g391-5-READY).

A run records its owner when it begins; :meth:`RunReaper.sweep` ends a
``running`` run only when it is this installation's, not parked on a person,
past its lease by more than the skew margin, has a POSITIVE death signal, and
its session lock can be taken without waiting. Anything else whose lease has
ended is ``suspect``: reported, never ended. It settles records only: nothing
here signals or kills a process.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import socket
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from prism_harness.errors import ErrorCode, HarnessError
from prism_harness.events import (
    HarnessEvents,
    RunCancelled,
    RunIndexOverflowed,
    RunReaped,
    RunSuspect,
)
from prism_harness.stores.base import SessionStore
from prism_harness.thread import Thread

__all__ = [
    "REAPER_HEARTBEAT_KEY",
    "RUN_INDEX_KEY",
    "ProcRunProbe",
    "ProcessIdentity",
    "ReapDecision",
    "RunIndex",
    "RunOwners",
    "RunProbe",
    "RunReaper",
    "StoreWorkerRegistry",
    "WorkerRegistry",
    "decide",
    "run_owner_from",
]

_log = logging.getLogger("prism_harness")

RUN_INDEX_KEY = "prism-harness:runs:running"
RUN_INDEX_MAX = 5000
#: ``{count}``: entries the cap dropped since a sweep last announced them.
RUN_INDEX_DROPPED_KEY = "prism-harness:runs:running:dropped"
#: The log key of a run that could not be indexed: such a run is never reaped.
#: Logged at WARNING on the ``prism_harness`` logger, the message the key itself,
#: with ``extra`` fields ``session_key``, ``run_id`` and ``error`` (the
#: exception's class name only, never its message). Hosts should alert on it.
RUN_INDEX_WRITE_FAILED_LOG = "prism-harness.run_index_write_failed"
REAPER_HEARTBEAT_KEY = "prism-harness:runs:reaper-heartbeat"
_LEASE_ID = re.compile(r"\A[0-9a-f]{32}\Z")
_START_IDENTITY = re.compile(r"\Alinux:([0-9a-f-]{36}):(pid:\[[0-9]{1,20}\]):([0-9]{1,20})\Z")

Clock = Callable[[], int]
ProbeStatus = Literal["alive", "gone", "unknown"]
RegistryVerdict = Literal["live", "expired", "gone", "unknown"]


def system_seconds() -> int:
    return int(time.time())


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def run_owner_from(owner: object) -> dict[str, Any] | None:
    """The owner a run record holds; None when it holds none, or one this
    runtime could not have written (a record is never repaired into one)."""
    if not isinstance(owner, dict):
        return None
    installation = owner.get("installation_id")
    host = owner.get("host")
    pid = owner.get("pid")
    started = owner.get("process_started_at")
    worker = owner.get("worker_id")
    lease_id = owner.get("lease_id")
    lease_until = owner.get("lease_until")
    if (
        (installation is not None and not isinstance(installation, str))
        or not isinstance(host, str)
        or host == ""
        or not _is_int(pid)
        or pid < 0  # type: ignore[operator]
        or (started is not None and not isinstance(started, str))
        or (worker is not None and not isinstance(worker, str))
        or not isinstance(lease_id, str)
        or _LEASE_ID.match(lease_id) is None
        or not _is_int(lease_until)
    ):
        return None
    return {
        "installation_id": installation,
        "host": host,
        "pid": pid,
        "process_started_at": started,
        "worker_id": worker,
        "lease_id": lease_id,
        "lease_until": lease_until,
    }


@dataclass(frozen=True)
class ProcessIdentity:
    """This process, as a run's owner records it."""

    host: str
    pid: int
    process_started_at: str | None


def host_name() -> str:
    name = socket.gethostname()
    return name if name else "unknown-host"


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return None


def start_ticks(pid: int) -> str | None:
    """Field 22 of /proc/<pid>/stat; None when the process is not visible."""
    stat = _read(f"/proc/{pid}/stat")
    if stat is None:
        return None
    close = stat.rfind(")")
    if close < 0:
        return None
    fields = stat[close + 1 :].split()
    ticks = fields[19] if len(fields) > 19 else None
    return ticks if ticks is not None and re.fullmatch(r"[0-9]{1,20}", ticks) else None


def start_identity(pid: int) -> str | None:
    """``linux:<boot_id>:pid:[<ns>]:<start ticks>``; None off Linux or unreadable."""
    if not sys.platform.startswith("linux") or pid <= 0:
        return None
    boot = _read("/proc/sys/kernel/random/boot_id")
    try:
        namespace: str | None = os.readlink("/proc/self/ns/pid")
    except OSError:
        namespace = None
    ticks = start_ticks(pid)
    if (
        boot is None
        or re.fullmatch(r"[0-9a-f-]{36}", boot.lower()) is None
        or namespace is None
        or re.fullmatch(r"pid:\[[0-9]+\]", namespace) is None
        or ticks is None
    ):
        return None
    return f"linux:{boot.lower()}:{namespace}:{ticks}"


def current_process() -> ProcessIdentity:
    return ProcessIdentity(host_name(), os.getpid(), start_identity(os.getpid()))


def _blank_to_none(value: str | None) -> str | None:
    return value if isinstance(value, str) and value.strip() != "" else None


class RunOwners:
    """Builds the owner a beginning run records."""

    def __init__(
        self,
        now: Clock | None = None,
        installation_id: str | None = None,
        worker_id: str | None = None,
        process: ProcessIdentity | None = None,
    ) -> None:
        self._now = now or system_seconds
        self._installation_id = _blank_to_none(installation_id)
        self._worker_id = _blank_to_none(worker_id)
        self._process = process

    def enabled(self) -> bool:
        return self._installation_id is not None

    def installation_id(self) -> str | None:
        return self._installation_id

    def owner(self, lease_seconds: int) -> dict[str, Any]:
        process = self._process or current_process()
        return {
            "installation_id": self._installation_id,
            "host": process.host,
            "pid": process.pid,
            "process_started_at": process.process_started_at,
            "worker_id": self._worker_id,
            "lease_id": secrets.token_hex(16),
            "lease_until": self._now() + max(1, int(lease_seconds)),
        }


class RunProbe(Protocol):
    """Is a run's owning process still there? Only ever LOOKS; ``unknown`` never reaps."""

    def status(self, owner: Mapping[str, Any]) -> ProbeStatus: ...


def hides_pids(mountinfo: str) -> bool:
    """Whether a /proc/self/mountinfo text mounts /proc with ``hidepid`` set to anything but ``0`` or ``off``.

    The LAST proc mount on exactly ``/proc`` is the one a read sees. No such
    mount, or an unreadable text, reads as hidden: what cannot be confirmed
    visible never yields a death signal.
    """
    options: str | None = None
    for line in mountinfo.split("\n"):
        split = line.find(" - ")
        if split < 0:
            continue
        before = line[:split].split(" ")
        after = line[split + 3 :].split(" ")
        if len(before) > 4 and before[4] == "/proc" and after[0] == "proc" and len(after) > 2:
            options = after[2]
    if options is None:
        return True
    return any(
        option.startswith("hidepid=") and option[8:] not in ("0", "off")
        for option in options.split(",")
    )


def pids_hidden() -> bool:
    """Whether this process's /proc hides other users' processes; True when that cannot be read."""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as handle:
            mounts = handle.read()
    except OSError:
        mounts = ""
    return hides_pids(mounts)


class ProcRunProbe:
    """The default probe: /proc on Linux, ``unknown`` anywhere else. The reads are injectable.

    A pid this process cannot see is a death signal ONLY when /proc shows it
    every process: under ``hidepid``, another user's live worker is invisible,
    so its absence answers ``unknown``. With an injected ``ticks_of`` and no
    ``hidden``, the table is taken to show everything.
    """

    def __init__(
        self,
        ticks_of: Callable[[int], str | None] | None = None,
        identity: Callable[[], str | None] | None = None,
        hidden: Callable[[], bool] | None = None,
    ) -> None:
        self._ticks_of = ticks_of or start_ticks
        self._identity = identity or (lambda: start_identity(os.getpid()))
        self._hidden = (
            hidden if hidden is not None else (pids_hidden if ticks_of is None else (lambda: False))
        )

    def status(self, owner: Mapping[str, Any]) -> ProbeStatus:
        recorded = owner.get("process_started_at")
        mine = self._identity()
        if not isinstance(recorded, str) or mine is None:
            return "unknown"
        theirs = _START_IDENTITY.match(recorded)
        ours = _START_IDENTITY.match(mine)
        if theirs is None or ours is None:
            return "unknown"
        if theirs.group(2) != ours.group(2):
            # Another PID namespace (another container): its pids mean nothing here.
            return "unknown"
        if theirs.group(1) != ours.group(1):
            # The machine has rebooted since: every process of that boot is gone.
            return "gone"
        ticks = self._ticks_of(int(owner["pid"]))
        if ticks is None and self._hidden():
            # Invisible is not gone: /proc hides other users' processes.
            return "unknown"
        # No such pid, or the pid now names a process that started at another time.
        return "alive" if ticks == theirs.group(3) else "gone"


class WorkerRegistry(Protocol):
    """Whether another host, or the worker itself, is known to be gone. Only ``expired`` and ``gone`` reap."""

    def beat(self, installation_id: str, host: str) -> None: ...

    def verdict(self, owner: Mapping[str, Any]) -> RegistryVerdict: ...


class StoreWorkerRegistry:
    """The default registry, in the durable store: the store expires ``:live`` by its own clock."""

    def __init__(self, store: SessionStore, ttl_seconds: int = 90) -> None:
        self._store = store
        self._ttl = ttl_seconds

    @staticmethod
    def key(installation_id: str, host: str) -> str:
        digest = hashlib.sha256(f"{installation_id}\0{host}".encode()).hexdigest()
        return f"prism-harness:hosts:{digest}"

    def beat(self, installation_id: str, host: str) -> None:
        key = self.key(installation_id, host)
        self._store.put(f"{key}:live", {"beat": True}, max(1, self._ttl))
        if self._store.get(f"{key}:seen") is None:
            self._store.put(f"{key}:seen", {"seen": True})

    def verdict(self, owner: Mapping[str, Any]) -> RegistryVerdict:
        installation = owner.get("installation_id")
        if not isinstance(installation, str):
            return "unknown"
        key = self.key(installation, str(owner.get("host")))
        if self._store.get(f"{key}:live") is not None:
            return "live"
        return "expired" if self._store.get(f"{key}:seen") is not None else "unknown"


class RunIndex:
    """The sessions with a ``running`` run: candidates for the reaper, never evidence."""

    @staticmethod
    def add(store: SessionStore, session_key: str, run_id: str, agent: str | None) -> None:
        def change(index: dict[str, Any]) -> dict[str, Any]:
            index.pop(session_key, None)
            index[session_key] = {"run": run_id, "thread": None, "agent": agent}
            keys = list(index)
            dropped = len(keys) - RUN_INDEX_MAX
            if dropped > 0:
                # Under the index lock, so no drop is ever lost to a race. Never
                # silent: the next sweep announces the count.
                store.put(RUN_INDEX_DROPPED_KEY, {"count": RunIndex.dropped(store) + dropped})
                for key in keys[:dropped]:
                    del index[key]
            return index

        def failed(error: Exception) -> None:
            _log.warning(
                RUN_INDEX_WRITE_FAILED_LOG,
                extra={"session_key": session_key, "run_id": run_id, "error": type(error).__name__},
            )

        _change_index(store, change, failed)

    @staticmethod
    def remove(store: SessionStore, session_key: str, run_id: str) -> None:
        RunIndex.remove_many(store, {session_key: run_id})

    @staticmethod
    def remove_many(store: SessionStore, runs: Mapping[str, str]) -> None:
        """Drop each entry while it still names its run: one write for the lot."""
        if not runs:
            return

        def change(index: dict[str, Any]) -> dict[str, Any]:
            for session_key, run_id in runs.items():
                entry = index.get(session_key)
                if isinstance(entry, dict) and entry.get("run") == run_id:
                    del index[session_key]
            return index

        _change_index(store, change)

    @staticmethod
    def dropped(store: SessionStore) -> int:
        """How many entries the cap has dropped since they were last taken."""
        count = (store.get(RUN_INDEX_DROPPED_KEY) or {}).get("count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return count
        return 0

    @staticmethod
    def take_dropped(store: SessionStore) -> int:
        """Take (read and reset) the dropped count, under the index lock. 0 when unreadable."""

        def locked() -> int:
            count = RunIndex.dropped(store)
            if count > 0:
                store.put(RUN_INDEX_DROPPED_KEY, {"count": 0})
            return count

        try:
            return store.with_lock(RUN_INDEX_KEY, locked, 10, 5)
        except Exception as error:  # noqa: BLE001 - never fails the sweep
            _log.error(
                "prism-harness: the run index overflow count could not be read (%s).",
                type(error).__name__,
            )
            return 0

    @staticmethod
    def all(store: SessionStore) -> dict[str, dict[str, Any]]:
        index = store.get(RUN_INDEX_KEY) or {}
        entries: dict[str, dict[str, Any]] = {}
        for session_key, entry in index.items():
            if isinstance(entry, dict) and isinstance(entry.get("run"), str):
                thread = entry.get("thread")
                agent = entry.get("agent")
                entries[str(session_key)] = {
                    "run": entry["run"],
                    "thread": thread if _is_int(thread) else None,
                    "agent": agent if isinstance(agent, str) else None,
                }
        return entries


def _change_index(
    store: SessionStore,
    change: Callable[[dict[str, Any]], dict[str, Any]],
    failed: Callable[[Exception], None] | None = None,
) -> None:
    def locked() -> None:
        index = dict(store.get(RUN_INDEX_KEY) or {})
        store.put(RUN_INDEX_KEY, change(index))

    try:
        store.with_lock(RUN_INDEX_KEY, locked, 10, 5)
    except Exception as error:  # noqa: BLE001 - a candidate list never fails the run
        if failed is not None:
            failed(error)
        else:
            _log.error(
                "prism-harness: the run index could not be updated (%s).", type(error).__name__
            )


@dataclass(frozen=True)
class ReapDecision:
    session_key: str
    run_id: str
    verdict: str
    reason: str | None = None


def decide(
    run: Mapping[str, Any] | None,
    run_id: str,
    installation_id: str | None,
    local_host: str,
    now: int,
    skew_margin: int,
    parked: bool,
    probe: RunProbe,
    registry: WorkerRegistry,
) -> tuple[str, str | None]:
    """Rules a-e of the reference's decision, in its order."""
    if run is None or run.get("id") != run_id or run.get("status") != "running":
        return ("gone", None)
    owner = run_owner_from(run.get("owner"))
    if (
        owner is None
        or installation_id is None
        or owner["installation_id"] is None
        or owner["installation_id"] != installation_id
    ):
        return ("not_ours", None)
    if parked:
        return ("parked", None)
    if now <= owner["lease_until"] + max(0, skew_margin):
        return ("live", None)
    if owner["host"] == local_host:
        status = probe.status(owner)
        if status == "gone":
            return ("dead", "process_gone")
        return ("suspect", "process_alive" if status == "alive" else "process_unknown")
    verdict = registry.verdict(owner)
    if verdict == "expired":
        return ("dead", "host_expired")
    if verdict == "gone":
        return ("dead", "worker_gone")
    return ("suspect", "host_live" if verdict == "live" else "host_unknown")


@dataclass
class RunReaper:
    """Ends ``running`` runs whose worker is provably dead. The fence: the
    session lock taken without waiting (the ephemeral store, and the durable
    one too when it is another store, since an indexed session may lock
    there), then the cancel lock, a re-read of the run under them, the write,
    and a new token in ``<sessionKey>:lease`` (the lease a locked turn proves
    it holds)."""

    ephemeral: SessionStore
    durable: SessionStore
    installation_id: str | None
    now: Clock = system_seconds
    probe: RunProbe = field(default_factory=ProcRunProbe)
    registry: WorkerRegistry | None = None
    host: str = field(default_factory=host_name)
    skew_margin: int = 30
    ttl_seconds: float | None = None
    events: HarnessEvents | None = None

    def __post_init__(self) -> None:
        if self.registry is None:
            self.registry = StoreWorkerRegistry(self.durable)

    def enabled(self) -> bool:
        return self.installation_id is not None

    def heartbeat(self) -> dict[str, int] | None:
        beat = self.durable.get(REAPER_HEARTBEAT_KEY)
        at = beat.get("at") if beat is not None else None
        return {"at": at} if _is_int(at) else None  # type: ignore[dict-item]

    def sweep(self, dry_run: bool = False) -> list[ReapDecision]:
        """Look at every indexed running run once. With ``dry_run``, act on nothing."""
        if not self.enabled():
            return []
        decisions: list[ReapDecision] = []
        gone: dict[str, str] = {}
        for session_key, entry in RunIndex.all(self.durable).items():
            try:
                decision = self._consider(session_key, entry, dry_run)
                decisions.append(decision)
                if decision.verdict == "gone":
                    gone[session_key] = entry["run"]
            except Exception as error:  # noqa: BLE001 - one session never stops the sweep
                _log.error(
                    "prism-harness: the run reaper could not read a session (%s).",
                    type(error).__name__,
                )
        if not dry_run:
            # The runs that ended on their own leave the index in one write.
            RunIndex.remove_many(self.durable, gone)
            # Never silent: runs the cap dropped are never reaped, so say how many, once.
            dropped = RunIndex.take_dropped(self.durable)
            if dropped > 0 and self.events is not None:
                self.events.emit(
                    RunIndexOverflowed(
                        session_key=RUN_INDEX_KEY, dropped=dropped, max=RUN_INDEX_MAX
                    )
                )
            self.durable.put(REAPER_HEARTBEAT_KEY, {"at": self.now()})
        return decisions

    def _consider(self, session_key: str, entry: dict[str, Any], dry_run: bool) -> ReapDecision:
        run_id = entry["run"]
        run = self._stored_run(session_key)
        owner = run_owner_from(run.get("owner")) if run is not None else None
        parked = (
            owner is not None
            and self.installation_id is not None
            and owner["installation_id"] == self.installation_id
            and run is not None
            and run.get("id") == run_id
            and run.get("status") == "running"
            and self._parked_on(session_key, run_id)
        )
        assert self.registry is not None
        verdict, reason = decide(
            run,
            run_id,
            self.installation_id,
            self.host,
            self.now(),
            self.skew_margin,
            parked,
            self.probe,
            self.registry,
        )
        if verdict == "gone":
            # Removed from the index by the sweep, in one write with the rest.
            return ReapDecision(session_key, run_id, "gone")
        if verdict == "suspect":
            if not dry_run:
                self._emit("run.suspect", session_key, run_id, run, entry["agent"], reason or "")
            return ReapDecision(session_key, run_id, "suspect", reason)
        if verdict != "dead":
            return ReapDecision(session_key, run_id, verdict)
        if owner is None:
            return ReapDecision(session_key, run_id, "not_ours")
        if dry_run:
            return ReapDecision(session_key, run_id, "reapable", reason)
        return self._reap(session_key, run_id, owner, reason or "", entry["agent"])

    def _reap(
        self, session_key: str, run_id: str, owner: dict[str, Any], reason: str, agent: str | None
    ) -> ReapDecision:
        outcome: dict[str, Any] = {"ended": "gone", "run": None}
        # Read before the locks: the end and the bump land only while the
        # lease is still this one, so a reaper that stalls past its lock never
        # takes (and ends the run of) a lease another holder took meanwhile.
        prior = self._lease_token(session_key)

        def under_cancel_lock() -> None:
            state = dict(self.ephemeral.get(f"{session_key}:ephemeral") or {})
            run = state.get("run") if isinstance(state.get("run"), dict) else None
            current = run_owner_from(run.get("owner")) if run is not None else None
            if (
                run is None
                or run.get("id") != run_id
                or run.get("status") != "running"
                or current is None
                or current["lease_id"] != owner["lease_id"]
            ):
                return
            cancelled = self._cancel_requested(session_key, run_id)
            at = datetime.fromtimestamp(self.now(), timezone.utc).isoformat()
            finished = {
                **run,
                "status": "cancelled" if cancelled else "failed",
                "failure": "cancelled" if cancelled else "reaped",
                **({"ended_as": "reaped"} if cancelled else {}),
                "reaped": {"reason": reason, "at": at},
                "finished_at": at,
            }
            # Under the run lease's own lock, taken without waiting: a run's
            # fenced write holds it, so a write in flight is never ended
            # under. The end and the bump each land only while the token read
            # here still holds; taken over meanwhile, nothing is written.
            lock_store = self._lease_store(session_key)
            lease_key = f"{session_key}:lease"

            def under_lease_lock() -> None:
                record = lock_store.get(lease_key)
                read = record.get("token") if isinstance(record, dict) else None
                if read != prior:
                    outcome["ended"] = "stale"
                    return

                def still() -> bool:
                    current = lock_store.get(lease_key)
                    return (current.get("token") if isinstance(current, dict) else None) == read

                if not _put_while(
                    self.ephemeral,
                    f"{session_key}:ephemeral",
                    {**state, "run": finished},
                    still,
                    self.ttl_seconds,
                ):
                    outcome["ended"] = "stale"
                    return
                # Bump the fence (the run lease key) where the session locks.
                _put_while(lock_store, lease_key, {"token": secrets.token_hex(16)}, still)
                outcome["ended"] = "cancelled" if cancelled else "failed"
                outcome["run"] = finished

            lock_store.with_lock(lease_key, under_lease_lock, 10, 0)

        def under_locks() -> None:
            self.ephemeral.with_lock(f"{session_key}:cancel-lock", under_cancel_lock, 10, 10)

        def session_locked() -> None:
            if self.durable is not self.ephemeral:
                self.durable.with_lock(session_key, under_locks, 30, 0)
            else:
                under_locks()

        try:
            # Never waits: a lease still held is the run's (or a resume's).
            self.ephemeral.with_lock(session_key, session_locked, 30, 0)
        except HarnessError as error:
            if error.code == ErrorCode.SESSION_LOCKED:
                return ReapDecision(session_key, run_id, "held", reason)
            raise
        if outcome["ended"] == "stale":
            # Another holder took the lease while this reap ran: its run.
            return ReapDecision(session_key, run_id, "held", reason)
        RunIndex.remove(self.durable, session_key, run_id)
        if outcome["ended"] == "gone" or outcome["run"] is None:
            return ReapDecision(session_key, run_id, "gone")
        self._emit(
            "run.cancelled" if outcome["ended"] == "cancelled" else "run.reaped",
            session_key,
            run_id,
            outcome["run"],
            agent,
            reason,
        )
        return ReapDecision(session_key, run_id, "reaped", reason)

    def _lease_token(self, session_key: str) -> object:
        """The run lease's token now; None when there is no record."""
        record = self._lease_store(session_key).get(f"{session_key}:lease")
        return record.get("token") if isinstance(record, dict) else None

    def _lease_store(self, session_key: str) -> SessionStore:
        """The store the session keeps its run lease in: the one holding the
        record (the ephemeral store unless only the durable one has it)."""
        key = f"{session_key}:lease"
        if self.durable is self.ephemeral or self.ephemeral.get(key) is not None:
            return self.ephemeral
        return self.durable if self.durable.get(key) is not None else self.ephemeral

    def _emit(
        self,
        kind: str,
        session_key: str,
        run_id: str,
        run: Mapping[str, Any] | None,
        agent: str | None,
        reason: str,
    ) -> None:
        if self.events is None:
            return

        def tag(key: str) -> str | None:
            value = run.get(key) if run is not None else None
            return value if isinstance(value, str) else None

        common: dict[str, Any] = {
            "run_id": run_id,
            "session_key": session_key,
            "parent_run_id": tag("parent_run_id"),
            "root_run_id": tag("root_run_id"),
            "turn_id": tag("turn_id"),
            "harness_agent": agent,
        }
        if kind == "run.cancelled":
            self.events.emit(RunCancelled(**common))
        elif kind == "run.reaped":
            self.events.emit(RunReaped(**common, reason=reason))
        else:
            self.events.emit(RunSuspect(**common, reason=reason))

    def _stored_run(self, session_key: str) -> dict[str, Any] | None:
        state = self.ephemeral.get(f"{session_key}:ephemeral")
        run = state.get("run") if state is not None else None
        return run if isinstance(run, dict) else None

    def _parked_on(self, session_key: str, run_id: str) -> bool:
        """The session's own parked-run reader: the paused row's run."""
        for entry in reversed(Thread(self.durable, f"{session_key}:thread").messages()):
            kind = entry.message.get("type")
            if kind == "user":
                return False
            if kind != "assistant":
                continue
            requests = entry.message.get("tool_approval_requests")
            paused = isinstance(requests, list) and any(isinstance(r, dict) for r in requests)
            return bool(paused and entry.run_id == run_id)
        return False

    def _cancel_requested(self, session_key: str, run_id: str) -> bool:
        """The G-285 cancel flag as the reference reads it: the session's own, or the run's tree."""
        flags = self.durable.get(f"{session_key}:cancel")
        if flags is not None and isinstance(flags.get("runs"), dict) and run_id in flags["runs"]:
            return True
        trees = self.durable.get(f"{session_key}:run-trees")
        runs = trees.get("runs") if trees is not None else None
        entry = runs.get(run_id) if isinstance(runs, dict) else None
        tree = entry.get("tree") if isinstance(entry, dict) else None
        return (
            isinstance(tree, dict)
            and isinstance(tree.get("session"), str)
            and isinstance(tree.get("run"), str)
            and self.durable.get(f"{tree['session']}:run-tree:{tree['run']}:cancelled") is not None
        )


def _put_while(
    store: SessionStore,
    key: str,
    payload: dict[str, Any],
    lease: Callable[[], bool],
    ttl_seconds: float | None = None,
) -> bool:
    """``store.put`` only while ``lease()`` holds: through the store's
    ``put_if_lease`` (checked in the same step as the write) when it has one,
    else checked just before the put. False, and nothing written, when not."""
    conditional = getattr(store, "put_if_lease", None)
    if callable(conditional):
        return bool(conditional(key, payload, lease, ttl_seconds))
    if not lease():
        return False
    store.put(key, payload, ttl_seconds)
    return True
