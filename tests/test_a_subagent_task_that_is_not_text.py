"""A subagent starts only on a task that is text and not empty: the person who approved the call
was shown the task as the model sent it. The model is scripted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_runtime import once

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    SubagentRunner,
    ToolRegistry,
    record_approval,
)

MODES = ModeRegistry(
    {
        "default": "guarded",
        "modes": {
            "guarded": {
                "system_prompt": "You delegate.",
                "tools": ["researcher"],
                "max_steps": 4,
                "requires_approval": ["researcher"],
                "subagents": {"researcher": {"mode": "child", "max_steps": 2}},
            },
            "child": {"system_prompt": "You look.", "tools": [], "max_steps": 2},
        },
    }
)
NOT_STARTED = "The [researcher] subagent did not start: its task has to be text."


@pytest.mark.parametrize(
    ("args", "started", "read"),
    [
        ({"task": "Look at A"}, 1, "Found."),
        ({"task": 5}, 0, NOT_STARTED),
        ({"task": True}, 0, NOT_STARTED),
        ({"task": None}, 0, NOT_STARTED),
        ({"task": ["Look at A"]}, 0, NOT_STARTED),
        ({}, 0, NOT_STARTED),
        ({"tsk": "Look at A"}, 0, NOT_STARTED),
        ({"task": ""}, 0, NOT_STARTED),
        ({"task": "  "}, 0, NOT_STARTED),
    ],
    ids=["control-text", "number", "true", "null", "list", "missing", "other", "empty", "blank"],
)
def test_it_does_not_start_on_anything_else(
    args: dict[str, Any], started: int, read: str, tmp_path: Path
) -> None:
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(tmp_path)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode("guarded").using_provider("anthropic").using_model("m")
    asked_child: list[LlmRequest] = []

    def child(request: LlmRequest) -> LlmResponse:
        asked_child.append(request)
        return LlmResponse(text="Found.", finish_reason="stop")

    inner = AgentRuntime(client=child, modes=MODES, tools=ToolRegistry())
    tool = SubagentRunner(harness, inner).tool(
        MODES.resolve("guarded").subagents["researcher"],
        session,
        RunContext.root("root", RunBudget(8)),
        "root",
    )
    requests: list[LlmRequest] = []
    runtime = AgentRuntime(
        client=once([LlmToolCall("c1", "researcher", args)], requests),
        modes=MODES,
        tools=ToolRegistry().register(tool),
    )

    [pending] = runtime.send(session, "go").pending_approvals
    assert pending.arguments == args
    record_approval(session, pending.id, True)
    runtime.send(session, "")

    results = [entry for row in requests[-1].messages for entry in row.get("tool_results") or []]
    assert len(asked_child) == started
    assert [entry["result"] for entry in results] == [read]
