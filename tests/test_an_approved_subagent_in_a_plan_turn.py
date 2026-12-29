"""An approved subagent of a plan's step, carried out by the next ``advance()``.

That turn holds the plan's shared budget. The subagent spends from the turn, and takes
no more steps than the run that asked for it had left. What ran is read first.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from test_an_approved_subagent_beside_a_message import (
    ASKS,
    approved,
    cancels,
    held_steps,
    outcomes,
    planned,
)
from test_plan_budget import Rig, pending

from prism_harness import LlmRequest, LlmResponse, Participant, record_approval

#: What each model step costs where a cost is counted.
STEP = 0.01


class Priced(Rig):
    """A model that says what each of its steps costs."""

    def _client(self, request: LlmRequest) -> LlmResponse:
        return replace(super()._client(request), cost_usd=STEP)


def reports(rig: Rig) -> None:
    """The turn itself: two model steps, and the plan's step is done."""
    rig.calls(("plan_complete_step", {"summary": "Looked it up."}))
    rig.text("Step done.")


def one_more_advance_runs_nothing(rig: Rig) -> None:
    ran, asked, budget = list(rig.ran), len(rig.requests), rig.budget()
    assert rig.advance().status == "done"
    assert (rig.ran, len(rig.requests), rig.budget()) == (ran, asked, budget)
    assert held_steps(rig) == {}
    assert len(outcomes(rig)) == 1


@pytest.mark.parametrize("max_steps", [5, 6, 9, 40], ids=["all-of-it", "tight", "a-turn", "wide"])
def test_it_runs_once_and_the_plan_is_charged_once(max_steps: int) -> None:
    """One turn may take 8 steps. The plan has 4, 5, 8 and 39 left."""
    rig = planned(max_steps)
    rig.calls(("lookup", {"q": "a"}))  # the subagent
    rig.text("Found it.")  # the subagent
    reports(rig)

    assert rig.advance().status == "ran"

    assert rig.ran == ["lookup"]
    assert outcomes(rig) == ["Found it."]
    assert rig.budget()["steps"] == 5
    assert held_steps(rig) == {}
    one_more_advance_runs_nothing(rig)


def test_it_runs_once_where_the_plan_has_a_cost_limit_and_the_turn_has_none() -> None:
    shared = {"mode": "shared", "max_steps": 40, "max_cost_usd": 1.0}
    rig = Priced({"budget": shared}, ASKS, subagents=True)
    rig.active(1)
    rig.calls(("research", {"task": "Look it up."}))
    rig.advance()
    approved(rig)
    rig.calls(("lookup", {"q": "a"}))  # the subagent
    rig.text("Found it.")  # the subagent
    reports(rig)

    assert rig.advance().status == "ran"

    assert rig.ran == ["lookup"]
    assert outcomes(rig) == ["Found it."]
    assert rig.budget()["steps"] == 5
    assert rig.budget()["cost_usd"] == pytest.approx(5 * STEP)
    assert held_steps(rig) == {}
    one_more_advance_runs_nothing(rig)


def of_few_steps(max_steps: int, *before: str) -> Rig:
    """A plan with room, turns of ``max_steps``, and a lookup for each of ``before``
    in the turn that asked for the subagent."""
    shared = {"budget": {"mode": "shared", "max_steps": 40}}
    rig = Rig(shared, {**ASKS, "max_steps": max_steps}, subagents=True)
    rig.active(1)
    for q in before:
        rig.calls(("lookup", {"q": q}))
    rig.calls(("research", {"task": "Look it up."}))
    rig.advance()
    assert rig.budget()["steps"] == len(before) + 1
    [approval] = pending(rig)
    record_approval(rig.session, approval, True)
    assert rig.ran == ["lookup"] * len(before)
    return rig


def test_it_takes_no_more_than_the_run_that_asked_had_left() -> None:
    rig = of_few_steps(4, "z")
    for q in ("a", "b"):
        rig.calls(("lookup", {"q": q}))  # the subagent: two of the four steps were left
    reports(rig)  # the two steps the turn itself has left

    assert rig.advance().status == "ran"

    assert rig.ran == ["lookup"] * 3
    [outcome] = outcomes(rig)
    assert outcome.startswith("The [research] subagent stopped early:")
    assert rig.budget()["steps"] == 2 + 2 + 2
    assert held_steps(rig) == {}
    one_more_advance_runs_nothing(rig)


def test_it_does_not_run_when_the_run_that_asked_had_no_step_left() -> None:
    rig = of_few_steps(2, "z")
    reports(rig)

    assert rig.advance().status == "ran"

    assert rig.ran == ["lookup"]
    assert outcomes(rig) == ["The [research] subagent did not run: step budget exhausted."]
    assert rig.budget()["steps"] == 2 + 2
    assert held_steps(rig) == {}
    one_more_advance_runs_nothing(rig)


def test_a_question_it_asks_belongs_to_the_budget_of_the_plan() -> None:
    rig = planned(20)
    rig.calls(("weather", {"city": "Paris"}))  # the subagent asks
    reports(rig)
    rig.advance()
    assert rig.ran == []
    spent = rig.budget()["steps"]
    assert spent == 1 + 1 + 2
    child = rig.harness.for_(Participant("User", "ada")).session("chat::sub::research")
    [approval] = pending(rig, child)

    record_approval(child, approval, True)
    rig.text("Sunny.")
    rig.runtime.send(child, "")
    rig.text("Again.")
    rig.runtime.send(child, "")

    assert rig.ran == ["weather"]
    assert rig.budget()["steps"] == spent + 2
    assert held_steps(rig) == {}


def test_nothing_runs_once_the_plan_was_cancelled() -> None:
    rig = planned(5)
    rig.runtime.plan(rig.session).cancel(actor="user:7")
    before = len(rig.requests)

    assert rig.advance().status == "not_active"

    assert rig.ran == []
    assert len(rig.requests) == before
    cancelled = ["Not run: the plan this call was proposed under was cancelled."]
    assert outcomes(rig) == cancelled
    rig.text("Done.")
    rig.runtime.send(rig.session, "")
    assert rig.ran == []
    assert outcomes(rig) == cancelled


def test_a_cancel_by_an_approved_call_stops_the_turn_and_the_next_yes_stays() -> None:
    asks: dict[str, Any] = {"requires_approval": ["lookup", "research"]}
    rig = Rig({"budget": {"mode": "shared", "max_steps": 6}}, asks, subagents=True)
    rig.active(1)
    rig.calls(("lookup", {"q": "z"}), ("research", {"task": "Look it up."}))
    rig.advance()
    waiting = pending(rig)
    assert len(waiting) == 2
    for approval in waiting:
        record_approval(rig.session, approval, True)
    assert rig.ran == []
    cancels(rig)
    before = len(rig.requests)

    rig.advance()

    assert rig.ran == ["lookup"]
    assert outcomes(rig) == []
    assert len(rig.requests) == before
    assert held_steps(rig) == {}

    # The subagent keeps its yes, for the next turn.
    rig.on_lookup = None
    rig.calls(("lookup", {"q": "a"}))  # the subagent
    rig.text("Found it.")  # the subagent
    reports(rig)
    rig.advance()
    assert rig.ran == ["lookup", "lookup"]
    assert outcomes(rig) == ["Found it."]
    assert held_steps(rig) == {}
    one_more_advance_runs_nothing(rig)
