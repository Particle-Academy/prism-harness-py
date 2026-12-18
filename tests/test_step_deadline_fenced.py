"""A step deadline's run writes are fenced by the run lease.

When a step's deadline ends the run, the run's end is written with the
deadline's label: failed ``step_deadline_exceeded`` for a step-bound
deadline, completed ``budget_exhausted`` for the run's remaining time. If
another worker took the session's run lease while that step ran (it lapsed
while the model call was out), the run that lost it writes neither: the
stored run is exactly what the worker that now owns the session wrote.

Entered at ``send()``; the takeover happens inside the client call, from its
own thread (another worker's context), before the client stops at its
deadline. The step clock is replaced, so nothing sleeps.
"""

from __future__ import annotations

import tempfile
import threading
from collections.abc import Callable
from typing import Any

import pytest
from test_step_deadline import FakeClock, StreamStopped, a_runtime

from prism_harness import (
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    MemorySessionStore,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
)
from prism_harness import step_deadline as step_deadline_module


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(step_deadline_module, "clock", fake)
    return fake


def two_workers() -> tuple[Session, Callable[[], Session]]:
    """Two workers' views of one session, over shared stores."""
    directory = tempfile.mkdtemp(prefix="prism-harness-deadline-fenced-")
    locks = MemorySessionStore()

    def open_session() -> Session:
        harness = PrismHarness(
            drivers={"memory": lambda: locks, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        return harness.for_(Participant("User", 1)).session("deadline")

    first = open_session()
    first.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return first, open_session


def stopped_after_a_takeover(
    clock: FakeClock, open_session: Callable[[], Session], taken: list[dict[str, Any]]
) -> Callable[[LlmRequest], LlmResponse]:
    """A client that runs to its deadline and stops there; while it runs,
    another worker takes the session and writes the run as its own."""

    def take_over() -> None:
        other = open_session()
        locks = other._lock_store
        lease_key = f"{other.key()}:lease"
        locks.with_lock(lease_key, lambda: locks.put(lease_key, {"token": "other-worker"}), 10, 5)
        run = other.state().get("run")
        assert isinstance(run, dict)
        owned = {**run, "status": "running", "owner": "other-worker"}
        other._update_state(lambda state: {**state, "run": owned})
        taken.append(owned)

    def client(request: LlmRequest) -> LlmResponse:
        assert request.step_deadline is not None
        worker = threading.Thread(target=take_over)
        worker.start()
        worker.join(30)
        clock.now += request.step_deadline
        raise StreamStopped("partial")

    return client


def _code(error: HarnessError) -> str:
    return str(getattr(error.code, "value", error.code))


def test_a_step_deadline_failure_writes_no_run_end_once_the_lease_is_taken(
    clock: FakeClock,
) -> None:
    first, open_session = two_workers()
    taken: list[dict[str, Any]] = []
    runtime = a_runtime(stopped_after_a_takeover(clock, open_session, taken))

    with pytest.raises(HarnessError) as raised:
        runtime.send(first.with_step_deadline(5), "go")

    assert taken, "the takeover never ran"
    assert _code(raised.value) == "step_deadline_exceeded"
    stored = open_session().state().get("run")
    assert stored == taken[0]
    assert "deadline_failure" not in stored


def test_a_spent_time_budget_ending_a_step_writes_no_run_end_once_the_lease_is_taken(
    clock: FakeClock,
) -> None:
    first, open_session = two_workers()
    taken: list[dict[str, Any]] = []
    runtime = a_runtime(stopped_after_a_takeover(clock, open_session, taken))

    with pytest.raises(HarnessError) as raised:
        runtime.send(
            first.with_step_deadline(840),
            "go",
            context=RunContext.root("time-root", RunBudget(10, None, 60)),
        )

    assert taken, "the takeover never ran"
    assert _code(raised.value) == "session_lock_lost"
    stored = open_session().state().get("run")
    assert stored == taken[0]
    assert "deadline_failure" not in stored
