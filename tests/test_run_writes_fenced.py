"""Every durable write a run makes as its own is fenced by its session lease.

Its thread rows and run state already were. So are its run-tree record, the
records of a subagent child it starts (under the PARENT's lease: the parent
run writes them), the confirmation or undo of that start, the budget it gives
back (a child's delegation count, a run tree's or a plan's settle, a start's
released tree hold), the task it closes with the completion tool, and its plan
writes. A run that lost its lease writes none of them and fails
``session_lock_lost``. A budget DEBIT is not fenced: a run that lost its lease
can still be charged for a step it started, never credited.

Each probe lets the run reach the write, has another worker take the session
just before it (and, where it says so, write its own value), and then reads
the STORED output: the stale run left it exactly as it was.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_r18_g472 import _sessions
from test_runtime import GUARDED
from test_step_allowance import World

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    ToolRegistry,
)
from prism_harness import runtime as runtime_module
from prism_harness import session as session_module
from prism_harness.plans import budget, machine
from prism_harness.plans.ids import PlanIds
from prism_harness.plans.limits import PlanLimits
from prism_harness.plans.service import INDEX_KEY, Plans
from prism_harness.run_trees import RunTrees
from prism_harness.tasks import TaskCompletionTool

NEW_HOLDER = {"written_by": "the new holder"}


def _code(error: BaseException | None) -> str | None:
    if not isinstance(error, HarnessError):
        return None
    return str(getattr(error.code, "value", error.code))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    now = [1_900_000_000]
    monkeypatch.setattr(session_module, "lease_now", lambda: now[0])
    yield now


def take_over(session: Session, then: Callable[[], None] | None = None) -> None:
    """Another worker (its own thread, so its own context) takes the
    session's lease, its own well ahead, then makes its own write."""

    def take() -> None:
        store = session._lock_store
        key = f"{session.key()}:lease"
        store.with_lock(
            key,
            lambda: store.put(
                key,
                {
                    "token": "another-worker",
                    "run_id": None,
                    "holder": "elsewhere",
                    "expires_at": session_module.lease_now() + 100_000,
                },
            ),
            10,
            5,
        )
        if then is not None:
            then()

    worker = threading.Thread(target=take)
    worker.start()
    worker.join(30)


def stored_files(directory: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.json")):
        text = path.read_text(encoding="utf-8")
        found[str(json.loads(text)["key"])] = text
    return found


def raises_lost(entry: Callable[[], object]) -> BaseException | None:
    try:
        entry()
    except Exception as error:  # noqa: BLE001 - the probe reads what was raised
        return error
    return None


# -- a stale run start writes nothing -----------------------------------------


def test_a_run_start_whose_lease_was_retaken_writes_no_run_tree_and_no_run(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, open_session = _sessions()
    durable = first._durable
    trees_key = f"{first.key()}:run-trees"
    requests: list[LlmRequest] = []
    seen: list[dict[str, Any]] = []
    real = Session.resumes_cancelled_run

    def resumes(self: Session, prompt: str) -> bool:
        if not seen:
            # Between the run taking its lease and writing its start, another
            # worker takes the session and writes the run trees as its own.
            take_over(self, lambda: durable.put(trees_key, NEW_HOLDER))
            other = open_session()
            seen.append({"rows": other.thread().rows(), "state": other.state()})
        return real(self, prompt)

    monkeypatch.setattr(Session, "resumes_cancelled_run", resumes)

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="Hi.", finish_reason="stop")

    error = raises_lost(
        lambda: AgentRuntime(client=client, modes=GUARDED, tools=ToolRegistry()).send(first, "go")
    )

    assert _code(error) == "session_lock_lost"
    assert durable.get(trees_key) == NEW_HOLDER
    other = open_session()
    assert {"rows": other.thread().rows(), "state": other.state()} == seen[0]
    assert requests == []


# -- the park record ------------------------------------------------------------


def test_a_stale_run_writes_no_park_record(clock: list[int]) -> None:
    first, open_session = _sessions()
    seen: list[list[dict[str, Any]]] = []

    def client(request: LlmRequest) -> LlmResponse:
        take_over(open_session())
        seen.append(open_session().thread().rows())
        return LlmResponse(
            text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("p1", "echo", {})]
        )

    error = raises_lost(
        lambda: AgentRuntime(client=client, modes=GUARDED, tools=ToolRegistry()).send(first, "go")
    )

    assert _code(error) == "session_lock_lost"
    assert open_session().thread().rows() == seen[0]


# -- a runner start: the child's records, under the parent's lease ------------


def test_a_start_from_a_parent_that_lost_its_lease_writes_no_child_records(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    child_key = f"{world.child().key()}:child"
    durable = world.root()._durable
    real = RunTrees.child_started
    took: list[bool] = []

    def child_started(self: RunTrees, session: Session, *args: Any, **kwargs: Any) -> Any:
        if not took:
            took.append(True)
            take_over(world.root(), lambda: durable.put(child_key, NEW_HOLDER))
        return real(self, session, *args, **kwargs)

    monkeypatch.setattr(RunTrees, "child_started", child_started)
    world.calls(("worker", {"task": "Do it."}))
    world.text("Fine.")

    error = raises_lost(lambda: world.runtime.send(world.root(), "go"))

    assert took
    assert _code(error) == "session_lock_lost"
    assert durable.get(child_key) == NEW_HOLDER
    # The tree hold the start took (a debit) stays: the stale start gives
    # nothing back, and the hold is charged in full once it expires.
    trees = {k: v for k, v in stored_files(world.directory).items() if ":run-tree:" in k}
    assert trees, "the start's tree hold was given back by a run that lost its lease"
    assert any(json.loads(text)["payload"].get("holds") for text in trees.values())


def test_a_parent_that_lost_its_lease_does_not_confirm_the_start(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    child_key = f"{world.child().key()}:child"
    durable = world.root()._durable
    real = RunTrees.committed
    seen: list[Any] = []

    def committed(self: RunTrees, member: Any, run_id: str | None = None) -> None:
        if not seen and run_id is not None and durable.get(child_key) is not None:
            take_over(world.root())
            seen.append(durable.get(child_key))
        real(self, member, run_id)

    monkeypatch.setattr(RunTrees, "committed", committed)
    world.calls(("worker", {"task": "Do it."}))
    world.text("Done.")
    world.text("Fine.")

    raises_lost(lambda: world.runtime.send(world.root(), "go"))

    assert seen, "the start never committed"
    # Confirmation is the parent's write: the provisional mark stays. (The
    # child's own delegation settle is covered by the nested-run tests
    # below, so its count is not part of this probe.)
    after = durable.get(child_key)
    assert isinstance(after, dict) and "provisional" in after

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in record.items() if k != "child_steps"}

    assert keep(after) == keep(seen[0])


def test_a_parent_that_lost_its_lease_does_not_undo_the_start(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    child_key = f"{world.child().key()}:child"
    durable = world.root()._durable
    real_undo = runtime_module.AgentRuntime._undo_start
    real_begin = Session.begin_run
    seen: list[Any] = []

    def begin_run(self: Session, run_id: str, *args: Any, **kwargs: Any) -> Session:
        if "::sub::" in self.scope:
            raise RuntimeError("the child's run could not begin")
        return real_begin(self, run_id, *args, **kwargs)

    def undo(self: AgentRuntime, session: Session, *args: Any, **kwargs: Any) -> None:
        if not seen:
            take_over(world.root())
            seen.append(durable.get(child_key))
        real_undo(self, session, *args, **kwargs)

    monkeypatch.setattr(Session, "begin_run", begin_run)
    monkeypatch.setattr(runtime_module.AgentRuntime, "_undo_start", undo)
    world.calls(("worker", {"task": "Do it."}))
    world.text("Fine.")

    raises_lost(lambda: world.runtime.send(world.root(), "go"))

    assert seen and seen[0] is not None
    assert durable.get(child_key) == seen[0]


# -- budget given back is fenced; budget taken is not ----------------------------


def test_a_child_delegation_settle_is_refused_after_the_lease_is_lost(clock: list[int]) -> None:
    first, open_session = _sessions()
    key = f"{first.key()}:child"
    first.claim_child_steps("run-1", 100, 300, True, lambda counted: 3)
    with first.run_lease(60):
        take_over(open_session())
        before = first._durable.get(key)
        error = raises_lost(lambda: first.settle_child_steps("run-1", 1))
    assert _code(error) == "session_lock_lost"
    assert first._durable.get(key) == before


def test_a_child_delegation_claim_still_charges_a_run_that_lost_its_lease(
    clock: list[int],
) -> None:
    first, open_session = _sessions()
    key = f"{first.key()}:child"
    first.claim_child_steps("run-0", 100, 300, True, lambda counted: 0)
    with first.run_lease(60):
        take_over(open_session())
        first.claim_child_steps("run-1", 100, 300, False, lambda counted: 2)
    stored = first._durable.get(key)
    assert isinstance(stored, dict)
    assert stored["child_steps"]["holds"]["run-1"]["steps"] == 2


def _tree(session: Session) -> tuple[RunTrees, dict[str, Any], str]:
    tree = {"session": session.key(), "run": "tree-run"}
    record_key = f"{session.key()}:run-tree:tree-run"
    session.plan_store().put(
        record_key,
        budget.open_ledger(
            "tree-run", {"mode": "shared", "max_steps": 10, "max_cost_micros": None}
        ),
    )
    member = {"route": "continue", "tree": tree, "spends": None, "depth": 1}
    return RunTrees(), member, record_key


def test_a_run_tree_settle_is_refused_after_the_lease_is_lost(clock: list[int]) -> None:
    first, open_session = _sessions()
    trees, member, record_key = _tree(first)
    run = RunContext.root("run-1", RunBudget(5))
    with first.run_lease(60):
        trees.root_run(first, "run-1", run, member, 300, 3)
        run.ledger.record_steps(1)
        take_over(open_session())
        before = first.plan_store().get(record_key)
        trees.finished(first, "run-1")
    assert isinstance(before, dict) and "run-1" in before["holds"]
    assert first.plan_store().get(record_key) == before


def test_a_run_tree_hold_still_charges_a_run_that_lost_its_lease(clock: list[int]) -> None:
    first, open_session = _sessions()
    trees, member, record_key = _tree(first)
    with first.run_lease(60):
        take_over(open_session())
        trees.root_run(first, "run-1", RunContext.root("run-1", RunBudget(5)), member, 300, 3)
    stored = first.plan_store().get(record_key)
    assert isinstance(stored, dict) and "run-1" in stored["holds"]


def _plans(session: Session) -> Plans:
    plans = Plans({"enabled": True}, index_store=session._durable)
    return plans


def _plan(revision: int) -> dict[str, Any]:
    return {"id": "plan-1", "revision": revision, "status": "active", "holdingApprovalId": None}


def test_a_plan_write_is_refused_after_the_lease_is_lost(clock: list[int]) -> None:
    first, open_session = _sessions()
    plans = _plans(first)
    plans.write(first, _plan(1), None)
    key = f"{first.key()}:plan"
    with first.run_lease(60):
        take_over(open_session())
        before = (first.plan_store().get(key), first._durable.get("prism-harness:plans:live"))
        error = raises_lost(lambda: plans.write(first, _plan(2), 1))
    assert _code(error) == "session_lock_lost"
    assert (first.plan_store().get(key), first._durable.get("prism-harness:plans:live")) == before


def test_a_host_plan_write_outside_any_run_is_not_fenced(clock: list[int]) -> None:
    first, open_session = _sessions()
    plans = _plans(first)
    take_over(open_session())
    plans.write(first, _plan(1), None)
    stored = first.plan_store().get(f"{first.key()}:plan")
    assert isinstance(stored, dict) and stored["plan"]["revision"] == 1


def test_a_plan_budget_settle_is_refused_after_the_lease_is_lost(clock: list[int]) -> None:
    first, open_session = _sessions()
    plans = _plans(first)
    key = f"{first.key()}:plan-budget"
    with first.run_lease(60):
        first.begin_run("run-1", "guarded", "anthropic", "m1")
        run = RunContext.root("run-1", RunBudget(5))
        # The plan's hold for this run, as plan_turn takes it (a debit).
        plans._budget_write_at(
            first.plan_store(),
            first.key(),
            "plan-1",
            {"mode": "shared", "max_steps": 10, "max_cost_micros": None},
            lambda state: budget.reserve(state, "run-1", 3, None, 100, 300),
        )
        plans._budget_turns["run-1"] = {
            "session": first.key(),
            "ledger": first.key(),
            "plan": "plan-1",
            "context": run,
            "steps": 0,
            "cost": 0.0,
            "unmetered": 0,
            "token": runtime_module._TURN_RUN.set(None),
        }
        run.ledger.record_steps(1)
        take_over(open_session())
        before = first.plan_store().get(key)
        plans._settle_turn(first)
    assert isinstance(before, dict) and "run-1" in before["holds"]
    assert first.plan_store().get(key) == before


# -- the run's task tool ------------------------------------------------------------


def test_a_task_the_model_closes_after_the_lease_is_lost_stays_open(clock: list[int]) -> None:
    first, open_session = _sessions()
    source = first.tasks()
    task = source.add("Do it.")
    assert source.claim("worker-1") is not None
    key = f"{first.key()}:tasks"
    seen: list[Any] = []

    class Taken:
        """The source, with the session taken over as the tool reads it:
        after the tool's renewal, before its write."""

        def find(self, task_id: str) -> Any:
            if not seen:
                take_over(open_session())
                seen.append(first._durable.get(key))
            return source.find(task_id)

        def claim(self, worker: str, lease_seconds: float | None = None) -> Any:
            return source.claim(worker, lease_seconds)

        def release(self, found: Any, worker: str, outcome: Any) -> None:
            source.release(found, worker, outcome)

        def pending(self) -> int:
            return int(source.pending())

    modes = ModeRegistry(
        {
            "default": "work",
            "modes": {"work": {"system_prompt": ".", "tools": ["complete_task"], "max_steps": 3}},
        }
    )
    replies = iter(
        [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    LlmToolCall("t1", "complete_task", {"task_id": task.id, "outcome": "done"})
                ],
            ),
            LlmResponse(text="Closed.", finish_reason="stop"),
        ]
    )
    runtime = AgentRuntime(
        client=lambda request: next(replies),
        modes=modes,
        tools=ToolRegistry().register(TaskCompletionTool(Taken(), "worker-1")),
    )
    first.using_mode("work")

    error = raises_lost(lambda: runtime.send(first, "go"))

    assert _code(error) == "session_lock_lost"
    assert seen
    assert first._durable.get(key) == seen[0]


# -- the session's own lock --------------------------------------------------------


def test_forget_drops_the_ephemeral_half_under_the_state_lock() -> None:
    first, _ = _sessions()
    taken: list[str] = []
    store = first._lock_store
    real = store.with_lock

    def with_lock(key: str, callback: Callable[[], Any], *args: Any, **kwargs: Any) -> Any:
        taken.append(key)
        return real(key, callback, *args, **kwargs)

    store.with_lock = with_lock
    first.forget()
    assert f"{first.key()}:ephemeral:write" in taken
    assert first.state() == {}


def test_ending_a_run_decides_from_the_run_as_stored_under_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel that settled the run between the end's first read and its
    write is seen: the run is not overwritten as failed."""
    first, open_session = _sessions()
    first.begin_run("11111111-1111-4111-8111-111111111111", "guarded", "anthropic", "m1")
    run_id = "11111111-1111-4111-8111-111111111111"
    real = Session.cancel_requested_for
    settled: list[bool] = []

    def cancel_requested_for(self: Session, asked: str) -> bool:
        if not settled:
            settled.append(True)

            def settle() -> None:
                other = open_session()
                other._update_state(
                    lambda state: {
                        **state,
                        "run": {
                            **state["run"],
                            "status": "cancelled",
                            "failure": "cancelled",
                            "settled_by_cancel": True,
                        },
                    }
                )

            worker = threading.Thread(target=settle)
            worker.start()
            worker.join(30)
        return real(self, asked)

    monkeypatch.setattr(Session, "cancel_requested_for", cancel_requested_for)
    monkeypatch.setattr(Session, "_cancel_supported", lambda self: False)

    ended = first.end_run(run_id, "failed", {"failure": "boom"})

    assert ended == ("cancelled", False)
    assert open_session().state()["run"]["status"] == "cancelled"


# -- a nested run's writes need every enclosing run's lease ---------------------


def _nested() -> tuple[Session, Session, Callable[[], Session]]:
    """A root session and its subagent child's, over shared stores."""
    directory = tempfile.mkdtemp(prefix="prism-nested-")
    locks = MemorySessionStore()

    def harness() -> PrismHarness:
        return PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def open_root() -> Session:
        return harness().for_(Participant("User", 1)).session("support")

    child = harness().for_(Participant("User", 1)).session("support::sub::worker")
    return open_root(), child, open_root


def _without_leases(files: dict[str, str]) -> dict[str, str]:
    return {key: text for key, text in files.items() if not key.endswith(":lease")}


def test_a_child_whose_root_lost_its_lease_writes_nothing_on_its_way_out(
    clock: list[int],
) -> None:
    """The root's lease is taken while its subagent child runs. The child
    stops at its next renewal, and none of its failure-path writes (its
    delegation settle, its run-tree refund, its rows, its run state) land,
    though its own lease was never taken."""
    world = World()
    seen: list[dict[str, str]] = []

    def take_root() -> None:
        take_over(world.root())
        seen.append(_without_leases(stored_files(world.directory)))

    # The root's first step delegates; the child's first step (the next model
    # call) is where the root's lease is taken, and it asks for a tool.
    world.on_request = lambda: setattr(world, "on_request", take_root)
    world.calls(("worker", {"task": "Do it."}))
    world.calls(("echo", {}))
    world.text("Done.")
    world.text("Fine.")

    error = raises_lost(lambda: world.runtime.send(world.root(), "go"))

    assert seen, "the child never ran"
    assert _code(error) == "session_lock_lost"
    assert world.ran == []
    assert _without_leases(stored_files(world.directory)) == seen[0]


def test_a_nested_runs_settle_is_refused_once_an_enclosing_run_lost_its_lease(
    clock: list[int],
) -> None:
    root, child, open_root = _nested()
    key = f"{child.key()}:child"
    child.claim_child_steps("run-1", 100, 300, True, lambda counted: 3)
    with root.run_lease(60), child.run_lease(60):
        take_over(open_root())
        before = child._durable.get(key)
        error = raises_lost(lambda: child.settle_child_steps("run-1", 1))
    assert _code(error) == "session_lock_lost"
    assert child._durable.get(key) == before


def test_a_nested_runs_write_holds_the_enclosing_leases_root_first(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, child, _ = _nested()
    key = f"{child.key()}:child"
    child.claim_child_steps("run-1", 100, 300, True, lambda counted: 3)
    store = root._lock_store
    real = store.with_lock
    taken: list[str] = []

    def with_lock(name: str, callback: Callable[[], Any], *args: Any, **kwargs: Any) -> Any:
        if name.endswith(":lease"):
            taken.append(name)
        return real(name, callback, *args, **kwargs)

    with root.run_lease(60), child.run_lease(60):
        taken.clear()
        with monkeypatch.context() as patch:
            patch.setattr(store, "with_lock", with_lock)
            child.settle_child_steps("run-1", 1)
    assert taken == [f"{root.key()}:lease", f"{child.key()}:lease"]
    stored = child._durable.get(key)
    assert isinstance(stored, dict) and stored["child_steps"]["steps"] == 1


def test_three_nested_runs_take_their_lease_locks_root_first(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root, its child, and that child's own child: a write of the innermost
    run takes the root's lease lock, then the middle run's, then its own."""
    root, middle, _ = _nested()
    leaf = (
        PrismHarness(
            drivers={"memory": lambda: root._lock_store, "files": lambda: root._durable},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        .for_(Participant("User", 1))
        .session("support::sub::worker::sub::deep")
    )
    key = f"{leaf.key()}:child"
    leaf.claim_child_steps("run-1", 100, 300, True, lambda counted: 3)
    store = root._lock_store
    real = store.with_lock
    taken: list[str] = []

    def with_lock(name: str, callback: Callable[[], Any], *args: Any, **kwargs: Any) -> Any:
        if name.endswith(":lease"):
            taken.append(name)
        return real(name, callback, *args, **kwargs)

    with root.run_lease(60), middle.run_lease(60), leaf.run_lease(60):
        taken.clear()
        with monkeypatch.context() as patch:
            patch.setattr(store, "with_lock", with_lock)
            leaf.settle_child_steps("run-1", 1)
    assert taken == [f"{root.key()}:lease", f"{middle.key()}:lease", f"{leaf.key()}:lease"]
    stored = leaf._durable.get(key)
    assert isinstance(stored, dict) and stored["child_steps"]["steps"] == 1


def test_a_nested_runs_lock_is_refused_once_an_enclosing_run_lost_its_lease(
    clock: list[int],
) -> None:
    """A tool of the child run takes the child session's lock while the
    root's lease is gone: the child's own lease still holds, but nothing it
    writes under the lock lands."""
    root, child, open_root = _nested()
    ran: list[bool] = []
    with root.run_lease(60), child.run_lease(60):
        take_over(open_root())

        def work(session: Session) -> None:
            ran.append(True)
            session.using_model("written-by-a-stale-run")

        error = raises_lost(lambda: child.lock(work))
    assert _code(error) == "session_lock_lost"
    assert child.model() is None


def test_a_nested_runs_write_is_refused_when_an_enclosing_lease_lapses_mid_write(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root's lease lapses after the chain was checked and before the
    store takes the child's write: the store's own check covers the whole
    chain, so the write does not land."""
    root, child, _ = _nested()
    key = f"{child.key()}:child"
    child.claim_child_steps("run-1", 100, 300, True, lambda counted: 3)
    real = FileSessionStore.put_if_lease
    lapsed: list[bool] = []

    def put_if_lease(self: FileSessionStore, name: str, *args: Any, **kwargs: Any) -> bool:
        if name == key and not lapsed:
            lapsed.append(True)
            clock[0] += 100  # past the root's 60s; the child's 600s still runs
        return real(self, name, *args, **kwargs)

    with root.run_lease(60), child.run_lease(600):
        before = child._durable.get(key)
        monkeypatch.setattr(FileSessionStore, "put_if_lease", put_if_lease)
        error = raises_lost(lambda: child.settle_child_steps("run-1", 1))
    assert lapsed
    assert _code(error) == "session_lock_lost"
    assert child._durable.get(key) == before


# -- the session lock and forget inside a turn that lost its lease ---------------


@pytest.mark.parametrize("lost", ["lapsed", "taken over"])
def test_a_lock_inside_a_turn_that_lost_its_lease_is_refused_and_leaves_the_lease(
    clock: list[int], lost: str
) -> None:
    first, open_session = _sessions()
    key = f"{first.key()}:lease"
    ran: list[bool] = []

    def work(session: Session) -> None:
        ran.append(True)
        session.using_model("written-by-a-stale-run")

    with first.run_lease(60):
        if lost == "lapsed":
            clock[0] += 120
        else:
            take_over(open_session())
        before = json.dumps(first._lock_store.get(key))
        error = raises_lost(lambda: first.lock(work))
        after = json.dumps(first._lock_store.get(key))
    assert _code(error) == "session_lock_lost"
    assert ran == []
    assert after == before
    assert open_session().model() == "m1"


def test_forget_inside_a_turn_whose_lease_lapsed_drops_nothing(clock: list[int]) -> None:
    first, open_session = _sessions()
    with first.run_lease(60):
        clock[0] += 120
        error = raises_lost(first.forget)
    assert _code(error) == "session_lock_lost"
    assert open_session().model() == "m1"


def test_a_forget_and_a_fenced_state_write_do_not_wait_on_each_other(clock: list[int]) -> None:
    """A turn whose lease lapsed calls forget while the worker that took the
    session over writes its state. Both take the lease lock before the state
    lock, so neither stalls: the forget is refused at once, the write lands."""
    stale, open_session = _sessions()
    store = stale._lock_store
    state_lock = f"{stale.key()}:ephemeral:write"
    lease_lock = f"{stale.key()}:lease"
    ready = threading.Event()
    writer_holds_lease = threading.Event()
    forget_moved = threading.Event()
    forgetting = threading.Event()
    real = store.with_lock
    results: dict[str, tuple[str | None, float]] = {}

    def with_lock(key: str, callback: Callable[[], Any], *args: Any, **kwargs: Any) -> Any:
        name = threading.current_thread().name
        if name == "forget" and not forgetting.is_set():
            name = ""  # its own run lease being taken, before the forget
        if name == "forget" and key == lease_lock:
            forget_moved.set()
        if name == "forget" and key == state_lock:

            def inside() -> Any:
                forget_moved.set()
                return callback()

            return real(key, inside, *args, **kwargs)
        if name == "write" and key == state_lock:
            # The writer holds the lease lock and is about to take the state
            # lock: the forget starts now, and the writer waits for it to move.
            writer_holds_lease.set()
            forget_moved.wait(10)
        return real(key, callback, *args, **kwargs)

    store.with_lock = with_lock

    def timed(name: str, entry: Callable[[], object]) -> None:
        started = time.monotonic()
        error = raises_lost(entry)
        results[name] = (
            "ok" if error is None else _code(error) or repr(error),
            time.monotonic() - started,
        )

    def forget() -> None:
        with stale.run_lease(60):
            ready.set()
            writer_holds_lease.wait(10)
            forgetting.set()
            timed("forget", stale.forget)

    def write() -> None:
        ready.wait(10)
        clock[0] += 120  # the stale turn's lease lapses
        other = open_session()
        with other.run_lease(60):
            timed("write", lambda: other.using_model("m2"))

    workers = [
        threading.Thread(target=forget, name="forget"),
        threading.Thread(target=write, name="write"),
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)

    assert results["forget"][0] == "session_lock_lost"
    assert results["write"][0] == "ok"
    assert max(elapsed for _, elapsed in results.values()) < 3
    assert open_session().model() == "m2"


# -- a runner start: no child record from a parent that lost its lease -----------


def test_a_parent_that_lost_its_lease_at_the_start_writes_nothing_to_the_child(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent's lease is taken after the start gate let the start through
    and before the child's records are written: not one write reaches the
    child's record key, not even one undone straight after."""
    world = World()
    child_key = f"{world.child().key()}:child"
    real_started = RunTrees.child_started
    real_put = FileSessionStore.put
    real_forget = FileSessionStore.forget
    took: list[bool] = []
    written: list[str] = []

    def child_started(self: RunTrees, session: Session, *args: Any, **kwargs: Any) -> Any:
        found = real_started(self, session, *args, **kwargs)
        if not took:
            take_over(world.root())
            took.append(True)
        return found

    def put(self: FileSessionStore, key: str, *args: Any, **kwargs: Any) -> None:
        if took and key == child_key:
            written.append("put")
        real_put(self, key, *args, **kwargs)

    def forget(self: FileSessionStore, key: str) -> None:
        if took and key == child_key:
            written.append("forget")
        real_forget(self, key)

    monkeypatch.setattr(RunTrees, "child_started", child_started)
    monkeypatch.setattr(FileSessionStore, "put", put)
    monkeypatch.setattr(FileSessionStore, "forget", forget)
    world.calls(("worker", {"task": "Do it."}))
    world.text("Fine.")

    error = raises_lost(lambda: world.runtime.send(world.root(), "go"))

    assert took
    assert _code(error) == "session_lock_lost"
    assert written == []


# -- plans: the live-plans index, and the hooks that reconcile ------------------


def test_the_live_plans_index_write_is_refused_after_the_lease_is_lost(
    clock: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lease is taken between a plan write and its index write: the plan
    write landed while the lease held, the index write does not."""
    first, open_session = _sessions()
    plans = _plans(first)
    plans.write(first, _plan(1), None)
    real = Plans._indexed
    seen: list[Any] = []

    def indexed(self: Plans, session_key: str, plan: Any) -> None:
        if not seen:
            take_over(open_session())
            seen.append(first._durable.get(INDEX_KEY))
        real(self, session_key, plan)

    monkeypatch.setattr(Plans, "_indexed", indexed)
    with first.run_lease(60):
        error = raises_lost(lambda: plans.write(first, {**_plan(2), "status": "done"}, 1))
    assert _code(error) == "session_lock_lost"
    assert isinstance(seen[0], dict) and first.key() in seen[0]
    assert first._durable.get(INDEX_KEY) == seen[0]


def _proposed() -> dict[str, Any]:
    """A draft no approval holds: reconciling it rejects it (a write)."""
    limits = PlanLimits()
    draft = machine.check_draft(
        {
            "goal": "Ship it.",
            "steps": [{"title": "One", "instruction": "Do one.", "owner": "agent"}],
        },
        limits,
    )
    return machine.propose(draft, "digest", PlanIds(), 1_900_000_000, None, limits)


@pytest.mark.parametrize("hook", ["after_turn", "decided", "context"])
def test_a_plan_hook_that_reconciles_after_the_lease_is_lost_is_refused(
    clock: list[int], hook: str
) -> None:
    first, open_session = _sessions()
    plans = _plans(first)
    # A mode that runs with plans, as the runtime that owns them attaches.
    plans._attach(
        ModeRegistry(
            {"default": "work", "modes": {"work": {"system_prompt": "W.", "plans": True}}}
        ),
        None,
    )
    plans.write(first, _proposed(), None)
    key = f"{first.key()}:plan"
    with first.run_lease(60):
        take_over(open_session())
        before = first.plan_store().get(key)
        call = (
            (lambda: plans.context(first, "new message", "work"))
            if hook == "context"
            else (lambda: getattr(plans, hook)(first))
        )
        error = raises_lost(call)
    assert _code(error) == "session_lock_lost"
    assert first.plan_store().get(key) == before
