"""A runner start on a child session never runs beside another live run there.

The subagent runner's start takes the child's run lease like a resume does:
while another run on the child still holds an unexpired lease, the start is
refused ``child_busy`` (outcome ``denied``) before it writes anything or calls
the model. That holds whatever the child's delegation step holds say (one
older than ``lock_ttl`` and never renewed reads as no hold), and it holds for
a second start that runs entirely between the first start's lease take and
its hold claim. A start made inside the host run's own context (a tool or
hook of that run) does not share that run's lease either.

Entered at the public seam (``SubagentRunner.run``); the interleaving is
driven by a hook on the first start's gate read, with the second start on its
own thread and joined, so the order is fixed and no test sleeps.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from test_step_allowance import World
from test_step_allowance_r2 import child_requests, set_child_field
from test_step_allowance_r3 import delegate, steps_record

from prism_harness import Session, record_approval


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


def _another_worker(world: World) -> World:
    """Another worker over the same store, sharing the scripted client."""
    other = World.__new__(World)
    other.__dict__.update(world.__dict__)
    return other


def _live_lease(session: Session) -> bool:
    record = session._lock_store.get(f"{session.key()}:lease")
    return isinstance(record, dict) and isinstance(record.get("expires_at"), int)


def _child_state(world: World, name: str) -> dict[str, Any]:
    """The child's durable and ephemeral records a start would write."""
    child = world.child(name)
    keys = ("child", "thread", "run", "runs")
    return {
        key: (
            child._durable.get(f"{child.key()}:{key}"),
            child._ephemeral.get(f"{child.key()}:{key}"),
        )
        for key in keys
    }


@pytest.mark.parametrize("where", ["inside the host run", "on another thread"])
def test_a_start_is_refused_while_a_host_run_holds_the_child_after_its_hold_went_stale(
    where: str,
) -> None:
    world = World()
    world.run_child_in_runner("big")
    record_approval(world.fresh().child("big"), world.pending(world.child("big"))[0], True)
    seen: dict[str, Any] = {}

    def start_during_the_host_run() -> None:
        child = world.child("big")
        seen["host_lease_live"] = _live_lease(child)
        record = steps_record(child)
        for hold in record["holds"].values():
            hold["at"] -= 10_000  # older than lock_ttl, never renewed
        set_child_field(child, "child_steps", record)
        before, state = child_requests(world), _child_state(world, "big")

        def start() -> None:
            result = delegate(_another_worker(world), "big", "Again.")
            seen["outcome"] = result.outcome
            seen["text"] = result.text

        if where == "on another thread":
            thread = threading.Thread(target=start)
            thread.start()
            thread.join(30)
        else:
            start()
        seen["model_calls"] = child_requests(world) - before
        seen["unchanged"] = _child_state(world, "big") == state

    for q in range(3):
        world.calls(("lookup", {"q": q}))
    world.on_request = start_during_the_host_run
    world.fresh().runtime.send(world.child("big"), "")

    assert seen == {
        "host_lease_live": True,
        "outcome": "denied",
        "text": "The [big] subagent did not run: a turn on it is still running.",
        "model_calls": 0,
        "unchanged": True,
    }


def test_a_second_start_between_the_first_lease_take_and_hold_claim_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    seen: dict[str, Any] = {}
    original = Session.child_live_hold
    fired: list[bool] = []

    def gate_read(self: Session, now: int, hold_ttl: int) -> bool:
        if not fired and "::sub::" in self.scope:
            fired.append(True)
            seen["first_holds_lease"] = _live_lease(self)
            before = child_requests(world)

            def second() -> None:
                result = delegate(_another_worker(world), "worker", "Second.")
                seen["second"] = (result.outcome, result.text)

            thread = threading.Thread(target=second)
            thread.start()
            thread.join(30)
            seen["second_model_calls"] = child_requests(world) - before
        return original(self, now, hold_ttl)

    monkeypatch.setattr(Session, "child_live_hold", gate_read)
    world.text("First done.")
    first = delegate(world, "worker", "First.")

    assert seen == {
        "first_holds_lease": True,
        "second": ("denied", "The [worker] subagent did not run: a turn on it is still running."),
        "second_model_calls": 0,
    }
    assert (first.outcome, first.text) == ("completed", "First done.")
    assert child_requests(world) == 1
