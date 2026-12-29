"""A malformed call's raw argument text is never persisted, anywhere.

The model's raw argument text for a call whose arguments cannot be used is
replaced by the core marker ("]", flagged ``arguments_malformed``) on the
call. It must not survive anywhere else either: not in the provider-native
items a runtime-written row keeps for its replay (OpenAI Responses
``output_items``, Anthropic ``content_blocks``), not in a started row, an
event or any other stored byte. Checked by scanning every file the stores
wrote.
"""

from __future__ import annotations

import pathlib
import tempfile
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
)
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD

RAW = '{"city": "SECRET-RAW-TEXT'


def _provider_content(provider: str) -> dict[str, Any]:
    if provider == "openai":
        return {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": RAW,
                }
            ]
        }
    return {
        "content_blocks": [
            {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"raw": RAW}}
        ]
    }


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
def test_a_malformed_calls_raw_text_is_in_no_stored_byte(provider: str, gated: bool) -> None:
    directory = tempfile.mkdtemp(prefix="prism-raw-")
    ephemeral = tempfile.mkdtemp(prefix="prism-raw-eph-")
    harness = PrismHarness(
        drivers={
            "eph": lambda: FileSessionStore(ephemeral),
            "files": lambda: FileSessionStore(directory),
        },
        stores={"ephemeral": "eph", "durable": "files"},
    )
    session = (
        harness.for_(Participant("User", 1))
        .session("raw")
        .using_mode("chat")
        .using_provider(provider)
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("call-1", "lookup", RAW, "call-1")],  # type: ignore[arg-type]
            additional_content=_provider_content(provider),
        ),
        LlmResponse(text="done", finish_reason="stop"),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    ran: list[str] = []

    class Lookup:
        name = "lookup"

        def handle(self, args: dict[str, Any]) -> str:
            ran.append(self.name)
            return "ran"

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(Lookup()),
        modes=ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "tools": ["lookup"],
                        "max_steps": 4,
                        "requires_approval": ["lookup"] if gated else [],
                    }
                },
            }
        ),
    )
    runtime.send(session, "Look it up.")
    runtime.send(session, "And again.")
    assert ran == []

    step = next(e.message for e in session.thread().messages() if e.message.get("tool_calls"))
    assert step["tool_calls"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert step["tool_calls"][0]["arguments_malformed"] is True
    leaked = [
        str(path)
        for root in (directory, ephemeral)
        for path in pathlib.Path(root).rglob("*")
        if path.is_file()
        and "SECRET-RAW-TEXT" in path.read_text(encoding="utf-8", errors="replace")
    ]
    assert leaked == []
    # Nor is it sent again on a later request.
    assert all("SECRET-RAW-TEXT" not in repr(r.messages) for r in sent[1:])
