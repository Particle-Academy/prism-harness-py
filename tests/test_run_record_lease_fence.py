"""A run's own marks in its durable run record are fenced by its lease.

The marks a run writes into its record under ``<sessionKey>:run-trees``
(``resolves`` / ``resolved_by`` when it takes a parked step's approvals up,
``park_mark`` / ``park_offer`` when it parks, ``ended: "failed"`` when it
fails) are written only while the run still holds the session's run lease,
checked in the same step as the write. A worker whose lease another worker
took writes none of them: it neither takes up approvals the new owner is to
resolve, nor stamps a park or a failure over that owner's work.

Entered at the real seam (``AgentRuntime.send``). The takeover happens
inside the record's own write, after every earlier check has passed, so the
check that refuses it is the one made with the write.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import pytest
from test_runtime import GUARDED, CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)

T = TypeVar("T")


class _HookedStore(FileSessionStore):
    """Runs ``hook`` once, just before the next write of the run records
    (or of the key ``hooked_key`` names) whose payload ``matches``; and
    ``read_hook`` once, just before the next read of the run records."""

    def __init__(self, directory: str) -> None:
        super().__init__(directory)
        self.hook: Callable[[], None] | None = None
        self.matches: Callable[[str], bool] = lambda text: False
        self.hooked_key: Callable[[str], bool] = lambda key: key.endswith(":run-trees")
        self.read_hook: Callable[[], None] | None = None

    def get(self, key: str) -> dict[str, Any] | None:
        hook = self.read_hook
        if hook is not None and key.endswith(":run-trees"):
            self.read_hook = None
            hook()
        return super().get(key)

    def _fire(self, key: str, payload: dict[str, Any]) -> None:
        hook = self.hook
        if hook is None or not self.hooked_key(key):
            return
        if not self.matches(json.dumps(payload)):
            return
        self.hook = None
        hook()

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._fire(key, payload)
        super().put(key, payload, ttl_seconds)

    def put_if_lease(
        self,
        key: str,
        payload: dict[str, Any],
        lease: Callable[[], bool],
        ttl_seconds: float | None = None,
    ) -> bool:
        self._fire(key, payload)
        return super().put_if_lease(key, payload, lease, ttl_seconds)


class _HookedLocks(MemorySessionStore):
    """Runs ``on_lock`` once, as the next lock on the key ``locked_key``
    names is entered."""

    def __init__(self) -> None:
        super().__init__()
        self.on_lock: Callable[[], None] | None = None
        self.locked_key = ""

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        def entered() -> T:
            hook = self.on_lock
            if hook is not None and key == self.locked_key:
                self.on_lock = None
                hook()
            return callback()

        return super().with_lock(key, entered, ttl_seconds, wait_seconds)


@dataclass
class _Rig:
    locks: _HookedLocks
    durable: _HookedStore
    runtime: AgentRuntime
    counts: dict[str, int] = field(default_factory=dict)

    def bare(self) -> Session:
        """The session, opened without writing anything."""
        harness = PrismHarness(
            drivers={"memory": lambda: self.locks, "files": lambda: self.durable},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        return harness.for_(Participant("User", 1)).session("support")

    def session(self) -> Session:
        return self.bare().using_mode("guarded").using_provider("anthropic").using_model("m1")

    def records(self) -> dict[str, Any]:
        stored = self.durable.get(f"{self.bare().key()}:run-trees") or {}
        runs = stored.get("runs")
        return runs if isinstance(runs, dict) else {}

    def write_run_slot(self, run: dict[str, Any]) -> None:
        """Another worker stores ``run`` in the session's run slot."""
        key = f"{self.bare().key()}:ephemeral"
        stored = self.locks.get(key) or {}
        self.locks.put(key, {**stored, "run": run})

    def take_over(self) -> None:
        """Another worker takes the session's run lease."""
        self.locks.put(f"{self.bare().key()}:lease", {"token": "other-worker"})

    def approve_all(self) -> None:
        session = self.session()
        for entry in reversed(session.thread().messages()):
            requests = entry.message.get("tool_approval_requests")
            if requests:
                for request in requests:
                    record_approval(session, request["approval_id"], True)
                return
        raise AssertionError("No parked step.")

    def send(self, prompt: str) -> BaseException | None:
        try:
            self.runtime.send(self.session(), prompt)
        except Exception as error:  # noqa: BLE001 - the refusal under test
            return error
        return None


def _rig(fail_first_request: bool = False) -> _Rig:
    counts: dict[str, int] = {}
    state = {"requests": 0}

    def client(_request: Any) -> LlmResponse:
        state["requests"] += 1
        if fail_first_request and state["requests"] == 1:
            raise RuntimeError("provider unavailable")
        if state["requests"] == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "echo", {"value": "x"})],
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("shout", counts)),
    )
    durable = _HookedStore(tempfile.mkdtemp(prefix="prism-run-record-fence-"))
    return _Rig(_HookedLocks(), durable, runtime, counts)


def _code(error: BaseException | None) -> str | None:
    if not isinstance(error, HarnessError):
        return None
    return str(getattr(error.code, "value", error.code))


def _resolving(records: dict[str, Any]) -> list[str]:
    marks: list[str] = []
    for run_id, entry in records.items():
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("resolves"), str):
            marks.append(f"{run_id} resolves {entry['resolves']}")
        if isinstance(entry.get("resolved_by"), str):
            marks.append(f"{run_id} resolved_by {entry['resolved_by']}")
    return sorted(marks)


def test_records_who_resolves_the_approvals_while_the_run_holds_its_lease() -> None:
    rig = _rig()
    assert rig.send("go") is None
    asked = (rig.session().run() or {})["id"]
    assert isinstance(rig.records().get(asked, {}).get("park_mark"), str)
    rig.approve_all()

    assert rig.send("") is None

    assert rig.counts.get("echo") == 1
    resolver = (rig.session().run() or {})["id"]
    assert resolver != asked
    assert _resolving(rig.records()) == sorted(
        [f"{asked} resolved_by {resolver}", f"{resolver} resolves {asked}"]
    )


def test_takes_up_no_approvals_once_another_worker_took_the_lease() -> None:
    rig = _rig()
    assert rig.send("go") is None
    rig.approve_all()
    rig.durable.matches = lambda text: '"resolves"' in text or '"resolved_by"' in text
    rig.durable.hook = rig.take_over

    error = rig.send("")

    assert rig.durable.hook is None, "the takeover never ran"
    assert _code(error) == "session_lock_lost"
    assert rig.counts.get("echo", 0) == 0
    assert _resolving(rig.records()) == []


def test_marks_no_asking_run_resolved_by_a_worker_that_lost_the_lease_between_its_two_writes() -> (
    None
):
    rig = _rig()
    assert rig.send("go") is None
    asked = (rig.session().run() or {})["id"]
    rig.approve_all()
    # Only the second write: the ``resolves`` mark has already landed.
    rig.durable.matches = lambda text: '"resolved_by"' in text
    rig.durable.hook = rig.take_over

    error = rig.send("")

    assert rig.durable.hook is None, "the takeover never ran"
    assert _code(error) == "session_lock_lost"
    assert rig.counts.get("echo", 0) == 0
    assert "resolved_by" not in rig.records().get(asked, {})


def test_stores_no_park_mark_for_a_run_that_lost_its_lease() -> None:
    rig = _rig()
    rig.durable.matches = lambda text: '"park_mark"' in text
    rig.durable.hook = rig.take_over

    error = rig.send("go")

    assert rig.durable.hook is None, "the takeover never ran"
    assert _code(error) == "session_lock_lost"
    assert not any(
        isinstance(entry, dict) and "park_mark" in entry for entry in rig.records().values()
    )


def test_marks_no_run_failed_in_its_record_once_another_worker_took_the_lease() -> None:
    rig = _rig(fail_first_request=True)
    rig.durable.matches = lambda text: '"ended"' in text
    rig.durable.hook = rig.take_over

    error = rig.send("go")

    assert rig.durable.hook is None, "the takeover never ran"
    assert isinstance(error, RuntimeError)
    assert not any(
        isinstance(entry, dict) and entry.get("ended") == "failed"
        for entry in rig.records().values()
    )


def test_marks_a_run_failed_in_its_record_while_it_holds_its_lease() -> None:
    rig = _rig(fail_first_request=True)

    error = rig.send("go")

    assert isinstance(error, RuntimeError)
    assert any(
        isinstance(entry, dict) and entry.get("ended") == "failed"
        for entry in rig.records().values()
    )


def test_records_no_run_tree_entry_for_a_run_that_lost_its_lease_as_it_began() -> None:
    rig = _rig()
    rig.durable.matches = lambda text: '"depth"' in text
    rig.durable.hook = rig.take_over

    error = rig.send("go")

    assert rig.durable.hook is None, "the takeover never ran"
    assert _code(error) == "session_lock_lost"
    assert rig.records() == {}
    assert rig.counts.get("echo", 0) == 0


def _store_fault() -> None:
    raise OSError("store fault")


def _results(session: Session) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for entry in session.thread().messages():
        for result in entry.message.get("tool_results") or []:
            out.setdefault(result["tool_name"], []).append(result["result"])
    return out


def test_never_runs_an_approval_once_its_asking_run_is_stored_failed_after_the_resume_began() -> (
    None
):
    rig = _rig()
    assert rig.send("go") is None
    asked = (rig.session().run() or {})["id"]
    # The asking run fails, and the ``ended`` mark of its record is lost.
    rig.durable.matches = lambda text: '"ended"' in text
    rig.durable.hook = _store_fault
    try:
        rig.session().fail_run(asked, "boom")
    except OSError:
        pass
    assert rig.durable.hook is None, "the store fault never ran"
    assert "ended" not in rig.records().get(asked, {})
    rig.approve_all()
    # Mid-resume, once the resuming run has begun and holds the step's
    # lock: another worker stores the asking run, failed, in the run slot.
    failed = {**(rig.session().state().get("run") or {}), "id": asked, "status": "failed"}

    def arm() -> None:
        rig.durable.read_hook = lambda: rig.write_run_slot(failed)

    rig.locks.locked_key = rig.bare().key()
    rig.locks.on_lock = arm

    rig.send("")

    assert rig.locks.on_lock is None, "the step's lock was never entered"
    assert rig.durable.read_hook is None, "the slot write never ran"
    assert rig.counts == {}
    assert _results(rig.session()).get("echo") == [
        "Not run: the run this call was approved in ended failed."
    ]


def test_stores_no_park_mark_once_another_run_holds_the_run_slot_as_the_run_parks() -> None:
    rig = _rig()
    # Another run replaces the run slot just before the step is parked.
    rig.durable.hooked_key = lambda key: key.endswith(":thread")
    rig.durable.matches = lambda text: '"tool_approval_requests"' in text
    rig.durable.hook = lambda: rig.write_run_slot(
        {"id": "run-other", "status": "running", "mode": "guarded"}
    )

    rig.send("go")

    assert rig.durable.hook is None, "the slot write never ran"
    assert rig.counts == {}
    assert not any(
        isinstance(entry, dict) and "park_mark" in entry for entry in rig.records().values()
    )


def test_never_begins_a_parked_run_again_once_it_is_stored_failed_with_its_record_unmarked() -> (
    None
):
    rig = _rig()
    assert rig.send("go") is None
    asked = (rig.session().run() or {})["id"]
    rig.durable.matches = lambda text: '"ended"' in text
    rig.durable.hook = _store_fault
    try:
        rig.session().fail_run(asked, "boom")
    except OSError:
        pass
    assert rig.durable.hook is None, "the store fault never ran"
    assert "ended" not in rig.records().get(asked, {})

    with pytest.raises(HarnessError) as refused:
        rig.session().begin_run(asked, "guarded", "anthropic", "m1")

    assert _code(refused.value) == "run_id_taken"
    assert (rig.session().state().get("run") or {}).get("status") == "failed"
