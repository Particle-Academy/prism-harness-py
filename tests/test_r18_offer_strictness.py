"""A mode that names a tool no source supplies offers the tools that ARE
supplied, as the reference does; it does not refuse the turn.

Inside an agent namespace a name the namespace does not register is still
refused, as the reference refuses it there.
"""

from __future__ import annotations

import tempfile
from typing import Any

import pytest
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)


def _world(
    tools: list[str], *, approval: list[str] | None = None
) -> tuple[Any, AgentRuntime, list[list[str]], dict[str, int], list[LlmResponse]]:
    directory = tempfile.mkdtemp(prefix="prism-offer-strictness-")
    counts: dict[str, int] = {}
    offers: list[list[str]] = []
    replies: list[LlmResponse] = []
    registry = ToolRegistry().register(CountingTool("free", counts))
    modes = ModeRegistry(
        {
            "default": "m",
            "modes": {"m": {"tools": tools, "max_steps": 4, "requires_approval": approval or []}},
        }
    )

    def client(request: LlmRequest) -> LlmResponse:
        offers.append([tool.name for tool in request.tools])
        return replies.pop(0) if replies else LlmResponse(text="ok", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=modes, tools=registry)
    harness = PrismHarness(
        drivers={"f": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "f", "durable": "f"},
        runtime=runtime,
    )
    session = (
        harness.for_(Participant("User", 1))
        .session("p")
        .using_mode("m")
        .using_provider("openai")
        .using_model("x")
    )
    return session, runtime, offers, counts, replies


def test_a_mode_naming_an_unsupplied_tool_offers_the_rest() -> None:
    session, runtime, offers, _, _ = _world(["free", "ghost"])

    response = runtime.send(session, "go")

    assert response.text == "ok"
    assert offers == [["free"]]


def test_a_requested_list_naming_an_unsupplied_tool_offers_the_rest() -> None:
    session, runtime, offers, _, _ = _world(["*"])

    runtime.send(session, "go", ["free", "ghost"])

    assert offers == [["free"]]


def test_a_structured_turn_offers_the_rest() -> None:
    session, runtime, offers, _, replies = _world(["free", "ghost"])
    replies.append(LlmResponse(text='{"ok":true}', finish_reason="stop", structured={"ok": True}))

    runtime.send_structured(session, "go", {"type": "object"})

    assert offers == [["free"]]


def test_the_effective_tools_list_only_what_is_supplied() -> None:
    session, runtime, _, _, _ = _world(["free", "ghost"])

    assert [entry["name"] for entry in runtime.effective_tools(session)] == ["free"]


def test_a_supplied_call_parked_beside_the_unsupplied_name_runs_on_approval() -> None:
    session, runtime, offers, counts, replies = _world(["free", "ghost"], approval=["free"])
    replies.append(
        LlmResponse(text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "free", {})])
    )

    parked = runtime.send(session, "go")
    record_approval(session, parked.pending_approvals[0].id, True)
    runtime.send(session, "")

    assert counts == {"free": 1}
    assert all(offer == ["free"] for offer in offers)


def test_an_agent_namespace_still_refuses_a_name_it_does_not_register() -> None:
    directory = tempfile.mkdtemp(prefix="prism-offer-strictness-agent-")
    registry = ToolRegistry()
    registry.for_agent("helper").register(CountingTool("free", {}), owner="test")
    modes = ModeRegistry({"default": "m", "modes": {"m": {"tools": ["free"], "max_steps": 4}}})
    modes.for_agent("helper").register(
        "m", {"tools": ["free", "ghost"], "max_steps": 4}, "test"
    ).set_default("m")
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="ok", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=modes, tools=registry)
    harness = PrismHarness(
        drivers={"f": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "f", "durable": "f"},
        runtime=runtime,
    )
    session = (
        harness.for_agent("helper")
        .for_(Participant("User", 1))
        .session("p")
        .using_mode("m")
        .using_provider("openai")
        .using_model("x")
    )

    with pytest.raises(HarnessError) as refused:
        runtime.send(session, "go")

    assert refused.value.code == "tool_not_available"
    assert requests == []


def test_the_public_resolve_drops_a_name_no_source_supplies() -> None:
    registry = ToolRegistry().register(CountingTool("free", {}))

    assert list(registry.resolve(["free", "ghost"])) == ["free"]
    assert list(registry.resolve_detailed(["ghost"])) == []


def test_the_public_resolve_refuses_an_unsupplied_name_only_when_asked_to_be_strict() -> None:
    registry = ToolRegistry().register(CountingTool("free", {}))

    with pytest.raises(HarnessError) as refused:
        registry.resolve(["free", "ghost"], strict=True)

    assert refused.value.code == "tool_not_available"


def test_the_public_resolve_in_an_agent_namespace_still_refuses_an_unregistered_name() -> None:
    registry = ToolRegistry()
    registry.for_agent("helper").register(CountingTool("free", {}), owner="test")

    with pytest.raises(HarnessError) as refused:
        registry.for_agent("helper").resolve(["free", "ghost"])

    assert refused.value.code == "tool_not_available"
