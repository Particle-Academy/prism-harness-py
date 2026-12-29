"""A cap that is no finite number of zero or more is refused, wherever it is declared."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from test_runtime import a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    ModeRegistry,
    RunBudget,
    RunLedger,
    ToolRegistry,
)

NAN, INFINITE = float("nan"), float("inf")
SAID = {
    "max_steps": "A step budget must be a whole, non-negative number of steps.",
    "max_cost_usd": "A cost budget must be a finite, non-negative number of USD or null.",
    "max_seconds": "A time budget must be a finite, non-negative number of seconds or null.",
}


@pytest.mark.parametrize(
    ("cap", "value"),
    [
        *(("max_steps", value) for value in (-1, 2.5, NAN, INFINITE, "3", True)),
        *(("max_cost_usd", value) for value in (-1, NAN, INFINITE, "1.50", True)),
        *(("max_seconds", value) for value in (-1, NAN, INFINITE, "60", True)),
    ],
)
def test_a_budget_refuses_it(cap: str, value: Any) -> None:
    with pytest.raises(ValueError) as caught:
        RunBudget(**{"max_steps": 4, cap: value})
    assert str(caught.value) == SAID[cap]


@pytest.mark.parametrize(
    ("cap", "value"),
    [
        *(("max_steps", value) for value in (-1, 2.5, NAN, "3", True)),
        *(("max_cost_usd", value) for value in (-1, NAN, INFINITE, "1.50", True)),
        *(("max_seconds", value) for value in (-1, NAN, "60", True)),
    ],
)
def test_declared_limits_refuse_it(cap: str, value: Any) -> None:
    with pytest.raises(ValueError) as caught:
        RunBudget.from_config({"max_steps": 4, cap: value})
    assert str(caught.value) == SAID[cap]


def test_a_decimal_cap_declared_for_a_subagent_is_kept() -> None:
    declared = RunBudget.from_config({"max_cost_usd": Decimal("0.5")})
    assert declared.nested_within(RunBudget(8), RunLedger.start("root")).max_cost_usd == 0.5


def test_a_run_whose_subagent_declares_one_does_not_begin() -> None:
    child = {"mode": "chat", "max_cost_usd": "1.50"}
    mode = {"system_prompt": "", "tools": [], "max_steps": 4, "subagents": {"researcher": child}}
    asked: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        asked.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    session = a_session("chat")
    modes = ModeRegistry({"default": "chat", "modes": {"chat": mode}})
    with pytest.raises(HarnessError) as caught:
        AgentRuntime(client=client, modes=modes, tools=ToolRegistry()).send(session, "go")
    assert caught.value.code == "mode_malformed"
    assert (asked, session.thread().count()) == ([], 0)


@pytest.mark.parametrize(
    "budget",
    [(0, 0, 0), (4, None, None), (4, 0.5, 60), (4.0, 2, 2.5), (4, Decimal("0.5"), 60)],
    ids=["zero", "none", "usual", "other-number-kinds", "decimal"],
)
def test_control_a_budget_takes_it(budget: tuple[Any, Any, Any]) -> None:
    made = RunBudget(*budget)
    assert (made.max_steps, made.max_cost_usd, made.max_seconds) == budget
    RunLedger.start("root").exhaustion(made)


def test_control_limits_that_are_not_declared_stay_as_they_were() -> None:
    assert RunBudget.from_config({}) == RunBudget(8)
    assert RunBudget.from_config({"max_steps": None, "max_cost_usd": None}) == RunBudget(8)
    assert RunBudget.from_config({"max_steps": 2, "max_cost_usd": 1, "max_seconds": 60}) == (
        RunBudget(2, 1.0, 60)
    )
