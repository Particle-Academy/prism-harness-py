"""What the harness itself says to a model holds no reason the application gave
for a cancel, and no session key.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    FileSessionStore,
    HarnessError,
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
)

WHY = "card 4711 was reported stolen"
KEY = "support::User:1"
MODES = ModeRegistry(
    {
        "default": "chat",
        "modes": {
            "chat": {
                "system_prompt": "You delegate.",
                "tools": ["researcher"],
                "max_steps": 8,
                "subagents": {"researcher": {"mode": "child", "max_steps": 4}},
            },
            "child": {"system_prompt": "You look.", "tools": ["look"], "max_steps": 4},
        },
    }
)


class Look:
    name = "look"

    def handle(self, args: dict[str, Any]) -> str:
        return "seen"


def read_after(tmp_path: Path, cancelled_in: str | None, steps: int = 8) -> tuple[str, str | None]:
    """The subagent's result as the parent's model reads it, and why the parent
    says it stopped. The tree is cancelled in the model call of that agent."""
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(tmp_path)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode("chat").using_provider("anthropic").using_model("m")
    context = RunContext.root("root", RunBudget(steps))
    asked: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        asked.append(request)
        parent = request.system_prompt == "You delegate."
        if len(asked) > 2 or (parent and len(asked) > 1):
            return LlmResponse(text="done", finish_reason="stop")
        if request.system_prompt == cancelled_in:
            context.ledger.cancel(WHY)
        call = (
            LlmToolCall("c1", "researcher", {"task": "Look"})
            if parent
            else LlmToolCall("c2", "look", {})
        )
        return LlmResponse(text="So far.", finish_reason="tool_calls", tool_calls=[call])

    child = AgentRuntime(client=client, modes=MODES, tools=ToolRegistry().register(Look()))
    tool = SubagentRunner(harness, child).tool(
        MODES.resolve("chat").subagents["researcher"], session, context, "root"
    )
    runtime = AgentRuntime(client=client, modes=MODES, tools=ToolRegistry().register(tool))
    ended: AgentResponse = runtime.send(session, "go", context=context)
    runtime.send(session, "again")
    [text] = [
        entry["result"] for row in asked[-1].messages for entry in row.get("tool_results") or []
    ]
    return text, ended.stopped_because


def test_a_subagent_that_did_not_run(tmp_path: Path) -> None:
    text, why = read_after(tmp_path, "You delegate.")
    assert text == (
        "Not run: this run was stopped before this call was started. "
        "Call the tool again if it is still needed."
    )
    # The application still reads its own reason.
    assert why == WHY


def test_a_subagent_that_stopped_early(tmp_path: Path) -> None:
    text, why = read_after(tmp_path, "You look.")
    assert text == (
        "The [researcher] subagent stopped early: its run was cancelled. Partial answer: So far."
    )
    assert why == WHY


def test_control_a_spent_budget_is_still_named(tmp_path: Path) -> None:
    text, _ = read_after(tmp_path, None, steps=2)
    assert text == (
        "The [researcher] subagent stopped early: step budget exhausted (2 of 2 used). "
        "Partial answer: So far."
    )


def test_a_lock_that_is_held() -> None:
    store = MemorySessionStore()
    with pytest.raises(HarnessError) as caught:
        store.with_lock(KEY, lambda: store.with_lock(KEY, lambda: None, wait_seconds=0))
    assert caught.value.code == "session_locked"
    assert caught.value.message == (
        "Could not acquire the session lock within 0s. "
        "Another worker is holding it, so nothing was done under the lock."
    )


@pytest.mark.parametrize("payload", ["not json", "[]"])
def test_a_stored_payload_that_cannot_be_read(tmp_path: Path, payload: str) -> None:
    store = FileSessionStore(tmp_path)
    store.put(KEY, {"a": 1})
    store._path_for(KEY).write_text(payload, encoding="utf-8")
    with pytest.raises(HarnessError) as caught:
        store.get(KEY)
    assert caught.value.code == "unmappable_content"
    said = "is not valid JSON" if payload == "not json" else "is not an object"
    assert f"the stored payload {said}" in caught.value.message
    assert KEY not in caught.value.message
