"""A cost that is no finite number of zero or more is an unknown cost."""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import pytest
from test_runtime import a_session

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    ModeRegistry,
    RunBudget,
    RunContext,
    ToolRegistry,
)

MODES = ModeRegistry(
    {"default": "chat", "modes": {"chat": {"system_prompt": "", "tools": [], "max_steps": 8}}}
)


def second_send(cost: Any, cap: float | None) -> tuple[int, AgentResponse | None]:
    session = a_session("chat")
    asked: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        asked.append(request)
        return LlmResponse(text="done", finish_reason="stop", cost_usd=cost)

    runtime = AgentRuntime(client=client, modes=MODES, tools=ToolRegistry())
    context = RunContext.root("root", RunBudget(8, cap))
    ended = None
    for prompt in ("go", "again"):
        with suppress(TypeError):
            ended = runtime.send(session, prompt, context=context)
    return len(asked), ended


@pytest.mark.parametrize(
    "cost",
    [float("nan"), float("inf"), -1, -0.5, True, "0.01"],
    ids=["nan", "infinity", "negative", "a-negative-part", "true", "text"],
)
def test_the_run_stops_under_a_cap(cost: Any) -> None:
    calls, ended = second_send(cost, 5.0)
    assert (calls, ended is not None and ended.finish_reason) == (1, "budget_exhausted")
    assert "cannot be enforced" in ((ended and ended.stopped_because) or "")


@pytest.mark.parametrize("cost", [0, 0.0, 0.25, 2])
def test_control_a_cost_that_is_a_number_is_added(cost: float) -> None:
    calls, ended = second_send(cost, 5.0)
    assert (calls, ended is not None and ended.finish_reason) == (2, "stop")


@pytest.mark.parametrize("cost", [float("nan"), -1], ids=["nan", "negative"])
def test_control_without_a_cap_the_run_goes_on(cost: float) -> None:
    calls, ended = second_send(cost, None)
    assert (calls, ended is not None and ended.finish_reason) == (2, "stop")
