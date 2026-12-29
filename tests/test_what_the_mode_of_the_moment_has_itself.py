"""A subagent and the plan tools come with the mode that has them, and no ``*`` names them. After
a switch during a run a subagent's call runs only if the new mode declares the very same one,
and a plan tool only if the new mode has plans. The tools count their own runs.
"""

from __future__ import annotations

from typing import Any

import pytest
from delegating_desk import AGENT, CHANGES, NOT_OFFERED, WORKER, Desk

_BOTH = pytest.mark.parametrize("agent", [None, AGENT], ids=["general", "named-agent"])
_KINDS = pytest.mark.parametrize("kind", ["factory", "fixed"])
_PLANS: dict[str, dict[str, Any]] = {"plans": {"plans": True}, "no-plans": {}}


def _gone(name: str) -> str:
    return f"Not run: {name} is not available to this run."


@_BOTH
@_KINDS
@pytest.mark.parametrize("asks", [True, False], ids=["approved", "free"])
@pytest.mark.parametrize("change", CHANGES)
def test_a_subagent_runs_after_a_switch_only_as_the_new_mode_declares_it(
    change: str, asks: bool, kind: str, agent: str | None
) -> None:
    calls = ("turn", "research")
    desk = Desk(WORKER, CHANGES[change], kind=kind, agent=agent, asks=asks, calls=calls)
    if asks:
        desk.ask_and_approve()
        desk.send("")
    else:
        desk.send("go")

    assert desk.session().mode() == "second"
    assert desk.ran == (["turn", "look"] if change == "same" else ["turn"])
    if change != "same":
        assert desk.results()["research"] == (NOT_OFFERED if asks else _gone("research"))


@_BOTH
@_KINDS
@pytest.mark.parametrize("change", CHANGES)
def test_a_mode_offers_the_tool_of_a_subagent_only_as_it_declares_it(
    change: str, kind: str, agent: str | None
) -> None:
    desk = Desk(WORKER, CHANGES[change], kind=kind, agent=agent)
    desk.switch()
    desk.send("hello")

    # A factory builds what the mode declares. A tool that stands by itself keeps its own
    # subagent, and is a tool like any other where the mode declares none.
    offered = change != "not-declared" if kind == "factory" else change in ("same", "not-declared")
    assert ("research" in [tool.name for tool in desk.requests[0].tools]) is offered


@_BOTH
@pytest.mark.parametrize("second", _PLANS)
def test_a_mode_without_plans_asks_nobody_about_one(second: str, agent: str | None) -> None:
    desk = Desk(agent=agent, calls=("plan_draft",), **_modes(_PLANS[second]))
    desk.while_answering = desk.switch
    response = desk.send("go")

    assert desk.session().mode() == "second"
    assert len(response.pending_approvals) == (1 if second == "plans" else 0)
    desk.session().using_mode("first")
    plan = desk.runtime.plan(desk.session()).current()
    assert (plan is not None) is (second == "plans")
    if second == "no-plans":
        assert desk.results() == {"plan_draft": _gone("plan_draft")}


@_BOTH
@pytest.mark.parametrize("second", _PLANS)
def test_a_yes_to_a_plan_counts_only_while_the_mode_has_plans(
    second: str, agent: str | None
) -> None:
    desk = Desk(agent=agent, calls=("turn", "plan_draft"), **_modes(_PLANS[second]))
    for pending in desk.send("go").pending_approvals:
        desk.runtime.decide(desk.session(), pending.id, True)
    desk.send("")

    assert desk.ran == ["turn"]
    assert (desk.results()["plan_draft"] == _gone("plan_draft")) is (second == "no-plans")
    desk.session().using_mode("first")
    plan = desk.runtime.plan(desk.session()).current()
    assert plan is not None
    assert (plan.to_dict()["status"] == "active") is (second == "plans")


def _modes(second: dict[str, Any]) -> dict[str, Any]:
    return {"in_first": {"plans": True}, "in_second": second}
