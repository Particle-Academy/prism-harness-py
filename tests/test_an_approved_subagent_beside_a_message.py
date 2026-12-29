"""An approved subagent carried out beside a new message spends from the run that asked.

The turn with the new message stores no question and has a budget of its own. What the
subagent uses is taken from the run that asked for it: the steps that run had left, and
its plan's shared budget. What ran is read first.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_plan_budget import Rig, pending

from prism_harness import record_approval
from prism_harness.runtime import current_turn_run

ASKS = {"requires_approval": ["research"]}


def approved(rig: Rig) -> None:
    """The one question of the session has its yes, and nothing ran so far."""
    [approval] = pending(rig)
    record_approval(rig.session, approval, True)
    assert rig.ran == []


def planned(max_steps: int) -> Rig:
    """A plan whose step asked for a subagent, with one step of its budget used."""
    rig = Rig({"budget": {"mode": "shared", "max_steps": max_steps}}, ASKS, subagents=True)
    rig.active(1)
    rig.calls(("research", {"task": "Look it up."}))
    rig.advance()
    assert rig.budget()["steps"] == 1
    approved(rig)
    return rig


def held_steps(rig: Rig) -> dict[str, Any]:
    record = rig.runtime.plans.budget_record(rig.session, rig.plan()["id"]) or {}
    found: dict[str, Any] = record["holds"]
    return found


def outcomes(rig: Rig) -> list[str]:
    return [
        entry["result"]
        for row in rig.session.thread().messages()
        for entry in row.message.get("tool_results") or []
        if entry["tool_name"] == "research"
    ]


def test_it_spends_from_the_shared_budget_of_the_plan() -> None:
    rig = planned(10)
    rig.calls(("lookup", {"q": "a"}))  # the subagent
    rig.text("Found it.")  # the subagent
    rig.text("Answer.")  # the turn with the message

    answer = rig.runtime.send(rig.session, "Something else.")

    assert rig.ran == ["lookup"]
    assert answer.text == "Answer."
    # The two steps of the subagent, not the one of the message, and nothing is held.
    assert rig.budget()["steps"] == 3
    assert held_steps(rig) == {}

    rig.text("Another answer.")
    rig.runtime.send(rig.session, "And now?")
    assert rig.ran == ["lookup"]
    assert rig.budget()["steps"] == 3
    assert len(outcomes(rig)) == 1


def test_it_takes_no_more_than_the_plan_has_left() -> None:
    rig = planned(2)
    rig.calls(("lookup", {"q": "a"}))  # the subagent: its only step
    rig.calls(("lookup", {"q": "b"}))  # the turn with the message, on its own budget
    rig.text("Answer.")

    answer = rig.runtime.send(rig.session, "Something else.")

    assert rig.ran == ["lookup", "lookup"]
    assert answer.text == "Answer."
    assert rig.budget()["steps"] == 2
    [outcome] = outcomes(rig)
    assert outcome.startswith("The [research] subagent stopped early:")


def test_it_does_not_run_once_the_plans_budget_is_spent() -> None:
    rig = planned(1)
    before = len(rig.requests)
    rig.text("Answer.")

    answer = rig.runtime.send(rig.session, "Something else.")

    assert rig.ran == []
    # The one model step is that of the message, which is not the plan's.
    assert len(rig.requests) - before == 1
    assert answer.text == "Answer."
    assert rig.budget()["steps"] == 1
    assert outcomes(rig) == ["The [research] subagent did not run: step budget exhausted."]


def test_it_takes_no_more_than_the_run_that_asked_had_left() -> None:
    rig = Rig(mode={**ASKS, "plans": False, "max_steps": 3}, subagents=True)
    rig.calls(("research", {"task": "Look it up."}))
    rig.runtime.send(rig.session, "Go")
    approved(rig)
    before = len(rig.requests)
    for q in ("a", "b"):
        rig.calls(("lookup", {"q": q}))  # the subagent: two of the three steps were left
    for q in ("c", "d"):
        rig.calls(("lookup", {"q": q}))  # the message has all three of its own
    rig.text("Answer.")

    answer = rig.runtime.send(rig.session, "Something else.")

    assert rig.ran == ["lookup"] * 4
    assert len(rig.requests) - before == 5
    assert answer.text == "Answer."
    [outcome] = outcomes(rig)
    assert outcome.startswith("The [research] subagent stopped early:")


def two_approved(rig: Rig, first: tuple[str, dict[str, Any]]) -> None:
    """One step with two approved calls, ``first`` and one to the weather."""
    rig.calls(first, ("weather", {"city": "Paris"}))
    rig.runtime.send(rig.session, "Go")
    waiting = pending(rig)
    assert len(waiting) == 2
    for approval in waiting:
        record_approval(rig.session, approval, True)
    assert rig.ran == []


def messages(rig: Rig) -> list[str]:
    rows = [entry.message for entry in rig.session.thread().messages()]
    return [row["content"] for row in rows if row["type"] == "user"]


def cancels(rig: Rig) -> None:
    """The first call cancels the turn it runs in."""

    def cancel() -> None:
        turn = current_turn_run(rig.session.key())
        assert turn is not None
        turn.ledger.cancel("stop")

    rig.on_lookup = cancel


@pytest.mark.parametrize("prompt", ["", "Something else."], ids=["no-message", "message"])
def test_a_call_that_cancels_its_turn_stops_the_next_approved_call(prompt: str) -> None:
    rig = Rig(mode={"requires_approval": ["lookup", "weather"], "plans": False})
    two_approved(rig, ("lookup", {"q": "a"}))
    cancels(rig)
    before = len(rig.requests)

    stopped = rig.runtime.send(rig.session, prompt)

    assert rig.ran == ["lookup"]
    assert stopped.stopped_because == "stop"
    assert len(rig.requests) == before
    assert messages(rig) == ["Go"]

    # The other call keeps its yes, for the next turn.
    rig.on_lookup = None
    rig.text("Done.")
    rig.runtime.send(rig.session, "")
    assert rig.ran == ["lookup", "weather"]


def test_a_cancel_by_the_last_approved_call_stops_the_turn_before_the_model() -> None:
    rig = Rig(mode={"requires_approval": ["lookup"], "plans": False})
    rig.calls(("lookup", {"q": "a"}))
    rig.runtime.send(rig.session, "Go")
    approved(rig)
    cancels(rig)
    before = len(rig.requests)

    stopped = rig.runtime.send(rig.session, "Something else.")

    assert rig.ran == ["lookup"]
    assert stopped.stopped_because == "stop"
    assert len(rig.requests) == before


def test_spent_steps_of_the_run_that_asked_refuse_the_subagent_only() -> None:
    asks = {"requires_approval": ["research", "weather"], "plans": False, "max_steps": 1}
    rig = Rig(mode=asks, subagents=True)
    two_approved(rig, ("research", {"task": "Look it up."}))
    before = len(rig.requests)
    rig.text("Answer.")

    answer = rig.runtime.send(rig.session, "Something else.")

    assert rig.ran == ["weather"]
    assert outcomes(rig) == ["The [research] subagent did not run: step budget exhausted."]
    assert answer.text == "Answer."
    assert len(rig.requests) - before == 1
