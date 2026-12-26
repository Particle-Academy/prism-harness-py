"""Every request answers each tool call exactly once, and the application's own
result wins over the text the harness wrote for that call.

A step whose calls had no result is replaced by a later step or message; the
harness answers each such call with its own text ("a later step replaced it",
"it may have run"). When the application records the call's real result after
that, the next request holds ONE result for the call: the real one. The store
keeps every row; only the request changes.

Each request is checked as the harness hands it to the client, and again as
prism-py's own OpenAI and Anthropic message maps turn it into a provider body.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from prism.providers.anthropic.maps import map_messages as anthropic_map
from prism.providers.openai.maps import map_messages as openai_map
from prism.value_objects.messages import SystemMessage, message_from_dict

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
    Session,
    ToolRegistry,
)

MODES = ModeRegistry(
    {
        "default": "pay",
        "modes": {
            "pay": {
                "system_prompt": "Careful.",
                "tools": ["pay", "other"],
                "max_steps": 4,
                "requires_approval": ["pay"],
            }
        },
    }
)
ARGS = {"to": "ALICE"}
FIXTURE = Path(__file__).parent / "fixtures" / "stored-0.5.4-replaced-then-real.json"


class Counting:
    def __init__(self, name: str, ran: list[str]) -> None:
        self._name = name
        self._ran = ran

    @property
    def name(self) -> str:
        return self._name

    def handle(self, args: dict[str, Any]) -> Any:
        self._ran.append(self._name)
        return f"{self._name} ran"


def a_session() -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-one-result-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    return harness.for_(Participant("User", 1)).session("support")


class Model:
    """Asks for c1 once when told to, then answers in text."""

    def __init__(self, ask: bool) -> None:
        self.ask = ask
        self.requests: list[LlmRequest] = []

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if self.ask:
            self.ask = False
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "pay", ARGS, result_id="c1")],
            )
        return LlmResponse(text="Done.", finish_reason="stop")


def a_runtime(model: Model, ran: list[str]) -> AgentRuntime:
    tools = ToolRegistry().register(Counting("pay", ran)).register(Counting("other", ran))
    return AgentRuntime(client=model, modes=MODES, tools=tools)


def result(call_id: str, name: str, args: dict[str, Any], text: str) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [
            {
                "tool_call_id": call_id,
                "tool_name": name,
                "args": args,
                "result": text,
                "tool_call_result_id": call_id,
                "artifacts": [],
            }
        ],
        "tool_approval_responses": [],
    }


def step(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "name": name, "arguments": args, "result_id": call_id}],
    }


def sent_for(request: LlmRequest, call_id: str) -> list[str]:
    """Every result the request holds for the call id, in order."""
    return [
        str(entry["result"])
        for message in request.messages
        for entry in message.get("tool_results") or []
        if entry["tool_call_id"] == call_id
    ]


def bodies(request: LlmRequest) -> dict[str, list[str]]:
    """Every tool result each provider body holds, in order; a map that refuses raises."""
    messages = [message_from_dict(m) for m in request.messages]
    anthropic = anthropic_map([m for m in messages if not isinstance(m, SystemMessage)])
    openai = openai_map(messages)
    return {
        "anthropic": [
            block["content"] if isinstance(block["content"], str) else json.dumps(block["content"])
            for item in anthropic
            if isinstance(item.get("content"), list)
            for block in item["content"]
            if block.get("type") == "tool_result"
        ],
        "openai": [item["output"] for item in openai if item.get("type") == "function_call_output"],
    }


def live(call: str, by: str) -> tuple[Model, list[str]]:
    """c1 is left without a result, replaced (or not), then the app records REAL."""
    session = a_session()
    model = Model(ask=call == "asked")
    ran: list[str] = []
    runtime = a_runtime(model, ran)
    if call == "asked":
        runtime.send(session, "go")
    else:
        session.thread().record([{"type": "user", "content": "go"}, step("c1", "pay", ARGS)])
    if by == "message":
        session.thread().record([{"type": "user", "content": "never mind"}])
    elif by == "step":
        session.thread().record([step("c2", "other", {}), result("c2", "other", {}, "OTHER")])
    if by != "nothing":
        runtime.send(session, "next")
    session.thread().record([result("c1", "pay", ARGS, "REAL")])
    for prompt in ("again", "later"):
        runtime.send(session, prompt)
    return model, ran


@pytest.mark.parametrize("by", ["step", "message", "nothing"])
@pytest.mark.parametrize("call", ["asked", "unasked"])
def test_the_application_result_is_the_one_result_the_model_reads(call: str, by: str) -> None:
    model, ran = live(call, by)

    after = model.requests[-2:]
    assert [sent_for(request, "c1") for request in after] == [["REAL"], ["REAL"]]
    # Each call's result comes right after its own step: c1's, then c2's.
    results = ["REAL", "OTHER"] if by == "step" else ["REAL"]
    assert [bodies(request) for request in after] == [
        {"anthropic": results, "openai": results},
        {"anthropic": results, "openai": results},
    ]
    assert ran == []


def stored_rows() -> dict[str, list[dict[str, Any]]]:
    """The rows prism-ai-harness 0.5.4 stored for each case, the copies left out."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {name: case["rows"] for name, case in data.items() if not name.startswith("copy")}


@pytest.mark.parametrize("case", sorted(stored_rows()))
def test_a_thread_stored_by_an_earlier_release_is_answered_once(case: str) -> None:
    rows = stored_rows()[case]
    session = a_session()
    thread = session.thread()
    thread._store.put(thread._key, {"messages": rows})
    model = Model(ask=False)
    ran: list[str] = []

    a_runtime(model, ran).send(session, "again")

    results = ["REAL", "OTHER"] if "step" in case.split(",")[0] else ["REAL"]
    assert sent_for(model.requests[-1], "c1") == ["REAL"]
    assert bodies(model.requests[-1]) == {"anthropic": results, "openai": results}
    assert ran == []
    assert [row["message"] for row in rows] == [
        row.message for row in session.thread().messages()[: len(rows)]
    ]
