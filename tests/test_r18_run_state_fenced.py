"""Run-state writes are fenced by the run lease, as thread writes are.

Once another worker has taken the session (the turn's lease lapsed while a
tool ran), the turn that lost it writes NOTHING more to the session: not its
rows, and not its run state either (the run's status and completion, from
the failure path included). A stale turn marking the run failed, or
completed, would overwrite the state of the worker that now owns it.

Entered at the real seam (``AgentRuntime.send``), with the takeover forced
inside the tool, so the interleaving is fixed.
"""

from __future__ import annotations

import threading
from typing import Any

from test_r18_g472 import _sessions
from test_runtime import GUARDED, CountingTool

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
)


def test_a_turn_that_lost_its_lease_never_writes_the_run_state_again() -> None:
    first, open_session = _sessions()
    lease_key = f"{first.key()}:lease"
    taken: list[dict[str, Any]] = []

    class TakenOver(CountingTool):
        """The tool outlives the lease: another worker takes the session and
        writes the run state as its own."""

        def handle(self, args: dict[str, Any]) -> Any:
            # Another worker: its own OS thread, so its own context.
            worker = threading.Thread(target=take_over)
            worker.start()
            worker.join(30)
            return super().handle(args)

    def take_over() -> None:
        other = open_session()
        store = other._lock_store
        store.with_lock(
            lease_key,
            lambda: store.put(lease_key, {"token": "other-worker"}),
            10,
            5,
        )
        run = other.state().get("run")
        assert isinstance(run, dict)
        owned = {**run, "status": "running", "owner": "other-worker"}
        other._update_state(lambda state: {**state, "run": owned})
        taken.append(owned)

    counts: dict[str, int] = {}
    replies = iter(
        [
            LlmResponse(
                text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "shout", {})]
            ),
            LlmResponse(text="Done.", finish_reason="stop"),
        ]
    )
    runtime = AgentRuntime(
        client=lambda request: next(replies),
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(TakenOver("shout", counts)),
    )
    code = None
    try:
        runtime.send(first, "go")
    except HarnessError as error:
        code = str(getattr(error.code, "value", error.code))

    assert code == "session_lock_lost"
    assert counts == {"shout": 1}
    assert taken, "the takeover never ran"
    # The run state is exactly what the worker that took the session wrote.
    assert open_session().state().get("run") == taken[0]


def test_finishing_a_run_merges_into_the_run_as_stored_never_a_cached_read() -> None:
    """A field another worker writes on the run between this worker's read
    and its fail/complete write survives it: the finish is applied to the
    run as stored at the write, under the state lock, not to a cached copy."""
    for finish in ("fail", "complete"):
        first, open_session = _sessions()
        first.begin_run("run-1", "guarded", "anthropic", "m1")
        assert first.run() is not None  # this worker has the run cached

        other = open_session()
        other._update_state(
            lambda state: {**state, "run": {**state["run"], "noted_by": "other-worker"}}
        )

        if finish == "fail":
            first.fail_run("run-1", "boom")
        else:
            first.complete_run("run-1", "stop")
        stored = open_session().state()["run"]
        assert stored["noted_by"] == "other-worker", finish
        assert stored["status"] == ("failed" if finish == "fail" else "completed")


def test_beginning_a_provisional_run_keeps_the_run_it_replaced_as_stored() -> None:
    """A runner start's provisional run records the run it replaced as STORED
    at the write, never a cached copy another worker has changed since."""
    first, open_session = _sessions()
    first.begin_run("run-1", "guarded", "anthropic", "m1")
    assert first.run() is not None
    other = open_session()
    other._update_state(lambda state: {**state, "run": {**state["run"], "status": "completed"}})
    first.begin_run("run-2", "guarded", "anthropic", "m1", provisional=True)
    stored = open_session().state()["run"]
    assert stored["previous"]["status"] == "completed"
