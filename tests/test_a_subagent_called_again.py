"""A subagent that is called again while one of its earlier calls waited for a person.

While its question is open it is not started. Once a person has answered every question
and nothing carried the answers out yet, the start does so first and then gives the
subagent its new task. What ran is read first.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_run_starts import direct
from test_run_starts_r9 import in_the_window, start
from test_step_allowance import World

from prism_harness import RunBudget, RunContext, record_approval

WAITS = "The [worker] subagent did not run: it is waiting on a person's approval."


class Watched(list[str]):
    """What ran, with something that happens while the first call runs."""

    during: Callable[[], None] | None = None

    def append(self, name: str) -> None:
        super().append(name)
        during, self.during = self.during, None
        if during is not None:
            during()


def asked(world: World, count: int = 1) -> list[str]:
    """The subagent asked about ``count`` calls in one step."""
    world.calls(*[("echo", {"n": n}) for n in range(1, count + 1)])
    direct(world, world.root(), RunContext.root("host", RunBudget(8)), "First.")
    waiting = world.pending(world.child("worker"))
    assert len(waiting) == count and world.ran == []
    return waiting


def answer(world: World, approval: str, approved: bool, reason: str | None = None) -> None:
    record_approval(world.fresh().child("worker"), approval, approved, reason)


def told(world: World) -> list[str]:
    """What the conversation of the subagent holds, in order: its outcomes and tasks.
    An outcome that a later row of the step repeats counts once."""
    found: list[str] = []
    seen: list[dict[str, Any]] = []
    for entry in world.fresh().child("worker").thread().messages():
        row = entry.message
        if row["type"] == "user":
            found.append(str(row["content"]))
        new = [result for result in row.get("tool_results") or [] if result not in seen]
        seen += new
        found.extend(str(result["result"]) for result in new)
    return found


@pytest.mark.parametrize("path", ["direct", "tool"])
def test_it_is_not_started_while_its_question_is_open(path: str) -> None:
    world = World()
    waiting = asked(world)

    text = start(world, path, "New task.", answer=False)

    assert world.ran == []
    assert WAITS in text
    assert world.pending(world.child("worker")) == waiting
    assert told(world) == ["First."]


@pytest.mark.parametrize("path", ["direct", "tool"])
def test_a_stored_yes_is_carried_out_once_and_then_the_task_is_read(path: str) -> None:
    world = World()
    [approval] = asked(world)
    answer(world, approval, True)

    text = start(world, path, "New task.")

    assert world.ran == ["echo"]
    assert "Child answer." in text
    assert told(world) == ["First.", "ok", "New task."]

    world.text("Later.")
    world.fresh().runtime.send(world.child("worker"), "Hello.")
    assert "Child answer." in start(world, path, "One more.")
    assert world.ran == ["echo"]


@pytest.mark.parametrize("path", ["direct", "tool"])
def test_a_stored_no_is_read_before_the_task(path: str) -> None:
    world = World()
    [approval] = asked(world)
    answer(world, approval, False, "Not today.")

    text = start(world, path, "New task.")

    assert world.ran == []
    assert "Child answer." in text
    assert told(world) == ["First.", "Not today.", "New task."]


@pytest.mark.parametrize("path", ["direct", "tool"])
def test_one_open_question_of_two_keeps_it_from_starting(path: str) -> None:
    world = World()
    first, second = asked(world, 2)
    answer(world, first, True)

    text = start(world, path, "New task.", answer=False)

    assert world.ran == []
    assert WAITS in text
    assert world.pending(world.child("worker")) == [second]

    answer(world, second, False, "Only one.")
    assert "Child answer." in start(world, path, "New task.")
    assert world.ran == ["echo"]
    assert told(world) == ["First.", "ok", "Only one.", "New task."]


def test_a_start_cancelled_before_it_carries_the_yes_out_keeps_the_yes() -> None:
    world = World()
    [approval] = asked(world)
    answer(world, approval, True)
    context = RunContext.root("host", RunBudget(8))

    with pytest.MonkeyPatch.context() as patch:
        reached = in_the_window(world, patch, lambda: context.ledger.cancel("stop"))
        result: Any = direct(world.fresh(), world.root(), context, "New task.")

    assert world.ran == []
    assert reached == [1]
    assert result.outcome == "cancelled"
    assert result.text == "The [worker] subagent did not run: its run was cancelled."
    assert told(world) == ["First."]

    assert "Child answer." in start(world, "direct", "Again.")
    assert world.ran == ["echo"]
    assert told(world) == ["First.", "ok", "Again."]


def test_a_cancel_while_the_first_of_two_answered_calls_runs_keeps_the_other() -> None:
    world = World()
    for approval in asked(world, 2):
        answer(world, approval, True)
    context = RunContext.root("host", RunBudget(8))
    ran = Watched()
    ran.during = lambda: context.ledger.cancel("stop")
    world.ran = ran

    result: Any = direct(world.fresh(), world.root(), context, "New task.")

    assert world.ran == ["echo"]
    assert result.outcome == "cancelled"
    assert result.text == (
        "The [worker] subagent did not start its task: its run was cancelled. "
        "Calls it made may have run."
    )
    assert told(world) == ["First.", "ok"]

    assert "Child answer." in start(world, "direct", "Again.")
    assert world.ran == ["echo", "echo"]
    assert told(world) == ["First.", "ok", "ok", "Again."]
