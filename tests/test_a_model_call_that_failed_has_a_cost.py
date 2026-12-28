"""Under a cost cap a model call that failed counts as unknown cost, so the tree
stops. One the provider refused before it generated anything costs nothing.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from test_runtime import a_session

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessEvent,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    RunFinished,
    SubagentRunner,
    ToolRegistry,
)

MODES = ModeRegistry(
    {
        "default": "chat",
        "modes": {
            "chat": {
                "system_prompt": "You delegate.",
                "tools": ["researcher"],
                "max_steps": 8,
                "subagents": {"researcher": {"mode": "child", "max_steps": 2}},
            },
            "child": {"system_prompt": "You look.", "tools": [], "max_steps": 2},
        },
    }
)
DONE = LlmResponse(text="done", finish_reason="stop", cost_usd=0.01)


class ProviderError(Exception):
    """The shape of prism-ai-core's error."""

    def __init__(self, status: int | None, kind: str, body: str | None = None) -> None:
        super().__init__("no")
        self.status = status
        self.body = body or json.dumps({"error": {"type": kind, "message": "no"}})


def model(error: BaseException, asked: list[LlmRequest]) -> Callable[[LlmRequest], LlmResponse]:
    """Its first call fails."""

    def client(request: LlmRequest) -> LlmResponse:
        asked.append(request)
        if len(asked) == 1:
            raise error
        return DONE

    return client


def calls_after(error: BaseException, cap: float | None) -> tuple[int, str]:
    """A failed run and one more send with its context: the model calls, and how it ended."""
    session = a_session("child")
    asked: list[LlmRequest] = []
    runtime = AgentRuntime(client=model(error, asked), modes=MODES, tools=ToolRegistry())
    context = RunContext.root("root", RunBudget(8, cap))
    with pytest.raises(type(error)) as caught:
        runtime.send(session, "go", context=context)
    assert caught.value is error
    ended = runtime.send(session, "again", context=context)
    return len(asked), ended.finish_reason


FAILED = pytest.mark.parametrize(
    "error",
    [
        TimeoutError("no answer"),
        ProviderError(500, "api_error"),
        ProviderError(None, "overloaded_error"),
        ProviderError(None, "invalid_request_error"),
        ProviderError(429, "rate_limit_error"),
        ProviderError(400, "billing_error"),
        ProviderError(401, "", '{"detail": "Unauthorized"}'),
        ProviderError(403, "", "<html>"),
        ProviderError(400, "", "[" * 200_000),
        KeyboardInterrupt(),
    ],
    ids=[
        "timeout",
        "500",
        "in-a-stream",
        "in-a-stream-of-a-known-type",
        "429",
        "400-of-another-type",
        "401-with-another-body",
        "403-with-no-json",
        "400-with-a-deep-body",
        "abandoned",
    ],
)


@FAILED
def test_the_next_send_with_the_same_context_asks_no_model(error: BaseException) -> None:
    assert calls_after(error, 5.0) == (1, "budget_exhausted")


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "not_found_error"),
    ],
)
def test_control_a_refused_request_costs_nothing(status: int, kind: str) -> None:
    assert calls_after(ProviderError(status, kind), 5.0) == (2, "stop")


@FAILED
def test_control_without_a_cap_the_next_send_goes_on(error: BaseException) -> None:
    assert calls_after(error, None) == (2, "stop")


def a_tree(tmp_path: Path, error: Exception, cap: float | None) -> tuple[list[str], str, object]:
    """A parent whose subagent's one model call fails: who was asked, how the
    parent ended, and the cost its last event tells."""
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(tmp_path)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode("chat").using_provider("anthropic").using_model("m")
    asked: list[str] = []
    told: list[HarnessEvent] = []
    events = HarnessEvents()
    events.listen(told.append)

    def client(request: LlmRequest) -> LlmResponse:
        asked.append(request.system_prompt)
        if request.system_prompt == "You look.":
            raise error
        if len(asked) > 1:
            return DONE
        return LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("c1", "researcher", {"task": "Look"})],
            cost_usd=0.01,
        )

    context = RunContext.root("root", RunBudget(8, cap))
    child = AgentRuntime(client=client, modes=MODES, tools=ToolRegistry())
    tool = SubagentRunner(harness, child).tool(
        MODES.resolve("chat").subagents["researcher"], session, context, "root"
    )
    runtime = AgentRuntime(
        client=client, modes=MODES, tools=ToolRegistry().register(tool), events=events
    )
    ended = runtime.send(session, "go", context=context)
    [cost] = [event.cost_usd for event in told if isinstance(event, RunFinished)]
    return asked, ended.finish_reason, cost


def test_a_parent_stops_after_its_subagents_failed_call(tmp_path: Path) -> None:
    asked, ended, _ = a_tree(tmp_path, TimeoutError(), 5.0)
    assert (asked, ended) == (["You delegate.", "You look."], "budget_exhausted")


def test_control_a_parent_goes_on_after_a_refused_request(tmp_path: Path) -> None:
    asked, ended, cost = a_tree(tmp_path, ProviderError(401, "authentication_error"), 5.0)
    assert (len(asked), ended, cost) == (3, "stop", pytest.approx(0.02))


def test_without_a_cap_the_parent_goes_on_and_the_total_is_unknown(tmp_path: Path) -> None:
    asked, ended, cost = a_tree(tmp_path, TimeoutError(), None)
    assert (len(asked), ended, cost) == (3, "stop", None)
