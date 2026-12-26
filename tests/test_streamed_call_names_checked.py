"""A streamed reply whose calls cannot each be named is refused whole: nothing of it
is stored, asked or run. The reply is the text a provider sends. prism-ai-core's own
chat stream reads it and refuses it, so none of its calls reaches the harness.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from prism.errors import PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.providers.openai.provider import OpenAI
from prism.streaming.events import ToolCallEvent
from prism.text.pending_request import PendingRequest
from prism.value_objects import ToolCall

import prism_harness as H


class _Provider:
    """The first reply streams a tool call under each of these names, in three
    pieces; None: no piece has a name."""

    def __init__(self, names: list[str | None]) -> None:
        self.names = names
        self.replies = 0

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.replies += 1
        return HttpStreamResponse(200, {"content-type": "text/event-stream"}, self._chunks())

    def _chunks(self) -> Iterator[str]:
        deltas: list[dict[str, Any]] = [{"content": "done"}]
        if self.replies == 1:
            deltas = []
            for index, name in enumerate(self.names):
                first: dict[str, Any] = {"arguments": ""}
                if name is not None:
                    first["name"] = name
                deltas.append(
                    {"tool_calls": [{"index": index, "id": f"call_{index}", "function": first}]}
                )
                deltas += [
                    {"tool_calls": [{"index": index, "function": {"arguments": piece}}]}
                    for piece in ("{", "}")
                ]
        end = "tool_calls" if self.replies == 1 else "stop"
        for delta, finish in [*((delta, None) for delta in deltas), ({}, end)]:
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            chunk = {"id": "c", "model": "m", "choices": [choice]}
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"


class _Pay:
    name = "pay"

    def __init__(self) -> None:
        self.ran = 0

    def handle(self, _arguments: dict[str, Any]) -> str:
        self.ran += 1
        return "PAID"


def _turn(folder: Path, names: list[str | None], asks: list[str]) -> dict[str, Any]:
    provider = _Provider(names)
    openai = OpenAI(
        api_key="k", url="http://test", api_format="chat_completions", stream_transport=provider
    )
    pay = _Pay()
    reached: list[str] = []

    def client(_request: H.LlmRequest) -> H.LlmResponse:
        request = PendingRequest().using("openai", "m").with_prompt("go").to_request()
        calls: list[ToolCall] = [
            event.tool_call
            for event in openai.stream(request)
            if isinstance(event, ToolCallEvent) and event.tool_call is not None
        ]
        reached.extend(call.name for call in calls)
        return H.LlmResponse(
            text="" if calls else "done",
            finish_reason="tool_calls" if calls else "stop",
            tool_calls=[
                H.LlmToolCall(call.id, call.name, call.decoded_arguments()) for call in calls
            ],
        )

    files = H.FileSessionStore(folder)
    harness = H.PrismHarness(
        drivers={"files": lambda: files}, stores={"ephemeral": "files", "durable": "files"}
    )
    session = harness.for_(H.Participant("User", 1)).session("support")
    modes = {"m": {"system_prompt": "x", "tools": ["pay"], "requires_approval": asks}}
    runtime = H.AgentRuntime(
        client=client,
        modes=H.ModeRegistry({"default": "m", "modes": modes}),
        tools=H.ToolRegistry().register(pay),
    )
    code: str | None = None
    raised: str | None = None
    try:
        runtime.send(session, "go")
    except H.HarnessError as error:
        code, raised = error.code, "harness"
    except PrismError as error:
        code, raised = error.code, "core"
    rows = [entry.message for entry in session.thread().messages()]
    return {
        "reached": reached,
        "ran": pay.ran,
        "asked": sum(len(row.get("tool_approval_requests", [])) for row in rows),
        "stored": [row["type"] for row in rows],
        "code": code,
        "raised": raised,
    }


@pytest.mark.parametrize("asks", [[], ["pay"], ["*"]], ids=["nobody", "for-pay", "for-every-tool"])
@pytest.mark.parametrize("names", [[None], ["pay", None], [None, "pay"]], ids=str)
def test_a_reply_whose_calls_cannot_each_be_named_is_refused_whole(
    tmp_path: Path, names: list[str | None], asks: list[str]
) -> None:
    turn = _turn(tmp_path / "names", names, asks)

    assert turn["reached"] == []
    assert (turn["ran"], turn["asked"], turn["stored"]) == (0, 0, ["user"])
    assert (turn["raised"], turn["code"]) == ("core", "invalid_tool_call_id")
    # The same reply with a name for each call runs the tool, or asks for it.
    named = _turn(tmp_path / "named", ["pay"] * len(names), asks)
    assert named["code"] is None
    assert (named["ran"], named["asked"]) == ((0, len(names)) if asks else (len(names), 0))
