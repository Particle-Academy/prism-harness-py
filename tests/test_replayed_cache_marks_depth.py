"""A mark in replayed provider content is removed at ANY depth: inside every
provider_tool_results entry, inside any block's ``content`` (a list or an
object), anywhere in a tool result (a block carrying ``tool_use_id``, or typed
``tool_result`` / ``*_tool_result``), and in a list of blocks nested in a
replayed list. A tool call's ``input`` is kept as the call ran, wherever it
sits, and so is data outside a block's content (a citation). The cases are
the reference's (fixtures/replayed-mark-depth.json, byte for byte), and the
oracle reads only the output. Entered at a send: the stored row as written,
as read, and the request the client receives."""

from __future__ import annotations

import copy
import json
import re
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
)
from prism_harness.stores.base import Durability

FIXTURE = (Path(__file__).parent / "fixtures" / "replayed-mark-depth.json").read_text(
    encoding="utf-8"
)
CASES: dict[str, dict[str, Any]] = json.loads(FIXTURE)

# Marks the stored turn may still hold, besides a tool call's input: data
# outside any block's content (a citation; a field a plain block holds,
# ``__proto__`` included), which the harness never reads.
ALLOWED = re.compile(r"^\$\.citations\.|^\$\.content_blocks\.\d+\.__proto__\.")
MARK_SHAPE = re.compile(r"^[A-Za-z_]+$")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


def fresh(name: str) -> dict[str, Any]:
    cases: dict[str, dict[str, Any]] = json.loads(FIXTURE)
    return cases[name]


def mark_paths(value: Any, path: str = "$") -> list[str]:
    """Every path in ``value`` holding a mark key, in any ASCII case, outside a tool call's input."""
    if isinstance(value, list):
        return [
            found
            for index, child in enumerate(value)
            for found in mark_paths(child, f"{path}.{index}")
        ]
    if not isinstance(value, dict):
        return []
    kind = value.get("type")
    is_use = isinstance(kind, str) and kind.endswith("_use")
    found: list[str] = []
    for key, child in value.items():
        if is_use and key == "input":
            continue
        if len(key) == 13 and MARK_SHAPE.match(key) and key.lower() == "cache_control":
            found.append(f"{path}.{key}")
        found.extend(mark_paths(child, f"{path}.{key}"))
    return found


def at(value: Any, path: str) -> Any:
    """The value at a dotted path, or the string 'missing'."""
    current = value
    for step in path.split("."):
        if isinstance(current, list) and step.isdigit() and int(step) < len(current):
            current = current[int(step)]
        elif isinstance(current, dict) and step in current:
            current = current[step]
        else:
            return "missing"
    return current


class DurableMemoryStore(MemorySessionStore):
    def durability(self) -> Durability:
        return Durability.DURABLE


class Lookup:
    @property
    def name(self) -> str:
        return "lookup"

    def handle(self, args: dict[str, Any]) -> Any:
        return "Found"


def rig() -> tuple[list[LlmRequest], AgentRuntime, Any, DurableMemoryStore]:
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(copy.deepcopy(request))
        return LlmResponse(text="Done.", finish_reason="stop")

    durable = DurableMemoryStore()
    modes = ModeRegistry(
        {
            "default": "chat",
            "modes": {
                "chat": {
                    "system_prompt": "P",
                    "tools": ["lookup"],
                    "max_steps": 6,
                    "sensitive": True,
                    "cache": {"system": "off", "conversation": "off", "key": "off"},
                }
            },
        }
    )
    runtime = AgentRuntime(client=client, modes=modes, tools=ToolRegistry().register(Lookup()))
    app = PrismHarness(
        drivers={"memory": MemorySessionStore, "durable": lambda: durable},
        stores={"ephemeral": "memory", "durable": "durable"},
    )
    session = app.for_(Participant("User", 1)).session("chat")
    session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return requests, runtime, session, durable


def step(content: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "x",
        "tool_calls": [],
        "tool_approval_requests": [],
        "additional_content": content,
    }


def round_trip(name: str) -> list[str]:
    """The turn as written, as read back, and as sent to the client."""
    _, _, first, first_store = rig()
    first.thread().record([{"type": "user", "content": "Hi"}, step(fresh(name))])
    stored = first_store.get(first.thread().key)
    assert stored is not None
    written = json.dumps(stored["messages"][1]["message"]["additional_content"])

    requests, runtime, second, second_store = rig()
    second_store.put(
        second.thread().key,
        {
            "messages": [
                {
                    "position": 1,
                    "message": {"type": "user", "content": "Hi"},
                    "run_id": None,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "position": 2,
                    "message": step(fresh(name)),
                    "run_id": "run-old",
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                    "harness": True,
                },
            ]
        },
    )
    read = json.dumps(second.thread().messages()[1].message["additional_content"])
    runtime.send(second, "Go on")
    row = next(message for message in requests[0].messages if message.get("type") == "assistant")
    return [written, read, json.dumps(row["additional_content"])]


@pytest.mark.parametrize("name", list(CASES))
def test_every_replayed_mark_is_removed_at_any_depth_on_write_read_and_wire(name: str) -> None:
    content = fresh(name)
    outputs = round_trip(name)

    for output in outputs:
        assert [path for path in mark_paths(json.loads(output)) if not ALLOWED.match(path)] == []
    # What was not a mark is kept exactly: every tool call input.
    for output in outputs:
        out = json.loads(output)
        for name_of_list in ("content_blocks", "provider_tool_results"):
            blocks = content.get(name_of_list)
            if not isinstance(blocks, list):
                continue
            for index, block in enumerate(blocks):
                kind = block.get("type") if isinstance(block, dict) else None
                if isinstance(kind, str) and kind.endswith("_use") and "input" in block:
                    assert json.dumps(at(out, f"{name_of_list}.{index}.input")) == json.dumps(
                        block["input"]
                    )
        if name == "c08_lookalikes_kept":
            assert output == json.dumps(content)
        if name == "c02_thinking_sig":
            assert at(out, "thinking_blocks.0.signature") == at(
                content, "thinking_blocks.0.signature"
            )
        if name == "c11_result_containing_use":
            assert json.dumps(at(out, "content_blocks.0.content.0.input")) == json.dumps(
                at(content, "content_blocks.0.content.0.input")
            )
        if name == "c14_other_ac_keys":
            assert json.dumps(at(out, "citations")) == json.dumps(content["citations"])
