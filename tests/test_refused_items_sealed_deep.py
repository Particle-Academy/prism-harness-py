"""A refused call's provider items are stored sealed at every depth.

An item naming a call whose arguments cannot be used is stored with its
identity keys only ("type", "id", "call_id", "name", "status") and its
argument fields ("arguments", "input", "partial_json", "args",
"parameters", and a Chat Completions "function"'s "arguments") as the core
marker; every other key of it is dropped. That holds for an item at any
depth: nested inside a wrapper item, or kept under a key that is not a
list. A wrapper that only holds such an item keeps everything else. A row
whose calls all run is stored exactly as written.

Entered where the real callers enter: the runtime storing a model's step
(``AgentRuntime.send``) and a host's ``thread().record``; every stored byte
is scanned, and every later request.

The expected stored forms are written out by hand: an oracle on output, not
a copy of the rule.
"""

from __future__ import annotations

import pathlib
import tempfile
from collections.abc import Callable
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

TOKEN = "ZQSEALDEEP"
RAW = TOKEN + " not json {"
ACCEPTED = '{"tz":"UTC"}'
SEALED = UNUSABLE_ARGUMENTS_RECORD


def _fc(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": "fc_1",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_1",
        "name": "clock",
        "arguments": text,
        **extra,
    }


#: Each shape's provider content, built around the text written in every
#: argument field: the raw text as the model sent it, or the marker for
#: what is expected stored once the call is refused.
SHAPES: dict[str, Callable[[str], dict[str, Any]]] = {
    "nested-item-in-the-item": lambda a: {
        "output_items": [_fc(a, extra={"id": "w", "arguments": a, "keep": "kept"})]
    },
    "nested-item-in-a-list-of-the-item": lambda a: {
        "output_items": [_fc(a, parts=[{"id": "p", "input": a}, {"text": "kept"}])]
    },
    "call-item-in-a-wrapper": lambda a: {
        "output_items": [{"id": "blk", "type": "wrapper", "content": [_fc(a)]}]
    },
    "call-item-two-wrappers-deep": lambda a: {
        "output_items": [
            {"type": "outer", "content": [{"type": "inner", "items": [_fc(a)], "n": 1}]}
        ]
    },
    "tool-use-block-in-a-wrapper": lambda a: {
        "content_blocks": [
            {
                "type": "group",
                "blocks": [
                    {"type": "text", "text": "kept"},
                    {"type": "tool_use", "id": "fc_1", "name": "clock", "input": a},
                ],
            }
        ]
    },
    "argument-field-under-another-key": lambda a: {
        "output_items": [_fc(a, metadata={"input": a, "note": "kept"})]
    },
    "other-argument-names-on-the-item": lambda a: {
        "output_items": [_fc(a, args=a, parameters=a, state={"deep": {"partial_json": a}})]
    },
    "call-item-under-a-key-that-is-not-a-list": lambda a: {
        "provider_state": {"last": _fc(a), "cursor": "kept"}
    },
    "other-key-on-the-item": lambda a: {"output_items": [_fc(a, raw_text=a, note="x")]},
    "wrapper-naming-the-call-by-another-link": lambda a: {
        "output_items": [
            {"type": "wrapper", "tool_call_id": "fc_1", "payload": {"arguments": a, "k": "kept"}}
        ]
    },
}


#: A refused call's item as stored: its identity and its sealed arguments.
_BASE = _fc(SEALED)

#: Each shape as stored once its call is refused.
REFUSED: dict[str, dict[str, Any]] = {
    "nested-item-in-the-item": {"output_items": [_BASE]},
    "nested-item-in-a-list-of-the-item": {"output_items": [_BASE]},
    "call-item-in-a-wrapper": {
        "output_items": [{"id": "blk", "type": "wrapper", "content": [_BASE]}]
    },
    "call-item-two-wrappers-deep": {
        "output_items": [
            {"type": "outer", "content": [{"type": "inner", "items": [_BASE], "n": 1}]}
        ]
    },
    "tool-use-block-in-a-wrapper": {
        "content_blocks": [
            {
                "type": "group",
                "blocks": [
                    {"type": "text", "text": "kept"},
                    {"type": "tool_use", "id": "fc_1", "name": "clock", "input": SEALED},
                ],
            }
        ]
    },
    "argument-field-under-another-key": {"output_items": [_BASE]},
    "other-argument-names-on-the-item": {
        "output_items": [{**_BASE, "args": SEALED, "parameters": SEALED}]
    },
    "call-item-under-a-key-that-is-not-a-list": {
        "provider_state": {"last": _BASE, "cursor": "kept"}
    },
    "other-key-on-the-item": {"output_items": [_BASE]},
    "wrapper-naming-the-call-by-another-link": {"output_items": [{"type": "wrapper"}]},
}


def _harness(directory: str) -> PrismHarness:
    return PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )


def _stored_strings(directory: str) -> list[str]:
    return [
        path.read_text(encoding="utf-8", errors="replace")
        for path in pathlib.Path(directory).rglob("*")
        if path.is_file()
    ]


class _Clock:
    name = "clock"

    def __init__(self) -> None:
        self.ran: list[dict[str, Any]] = []

    def handle(self, args: dict[str, Any]) -> str:
        self.ran.append(args)
        return "noon"


def _run(content: dict[str, Any], arguments: str) -> tuple[dict[str, Any], list[str], str, int]:
    directory = tempfile.mkdtemp(prefix="prism-seal-deep-")
    session = (
        _harness(directory)
        .for_(Participant("User", 1))
        .session("deep")
        .using_mode("chat")
        .using_provider("openai")
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("fc_1", "clock", arguments, "call_1")],  # type: ignore[arg-type]
            additional_content=content,
        ),
        LlmResponse(text="done", finish_reason="stop"),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    sent: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        sent.append(request)
        return responses.pop(0)

    clock = _Clock()
    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(clock),
        modes=ModeRegistry(
            {"default": "chat", "modes": {"chat": {"tools": ["clock"], "max_steps": 4}}}
        ),
    )
    runtime.send(session, "What time is it?")
    step = next(e.message for e in session.thread().messages() if e.message.get("tool_calls"))
    return step, [repr(r.messages) for r in sent[1:]], directory, len(clock.ran)


def _record(content: dict[str, Any], arguments: str) -> tuple[dict[str, Any], str]:
    directory = tempfile.mkdtemp(prefix="prism-seal-deep-host-")
    session = _harness(directory).for_(Participant("User", 1)).session("host")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "fc_1", "name": "clock", "arguments": arguments, "result_id": "call_1"}
                ],
                "additional_content": content,
            }
        ]
    )
    row: dict[str, Any] = session.thread().messages()[0].message
    return row, directory


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_runtime_stores_a_refused_calls_items_sealed_at_every_depth(shape: str) -> None:
    step, later, directory, ran = _run(SHAPES[shape](RAW), RAW)
    assert ran == 0
    assert step["tool_calls"][0]["arguments"] == SEALED
    assert step["tool_calls"][0]["arguments_malformed"] is True
    assert step["additional_content"] == REFUSED[shape]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []
    assert [text for text in later if TOKEN in text] == []


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_host_row_stores_a_refused_calls_items_sealed_at_every_depth(shape: str) -> None:
    row, directory = _record(SHAPES[shape](RAW), RAW)
    assert row["tool_calls"][0]["arguments"] == SEALED
    assert row["tool_calls"][0]["arguments_malformed"] is True
    assert row["additional_content"] == REFUSED[shape]
    assert [text for text in _stored_strings(directory) if TOKEN in text] == []


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_runtime_stores_a_row_whose_call_runs_exactly_as_written(shape: str) -> None:
    step, _, _, ran = _run(SHAPES[shape](ACCEPTED), ACCEPTED)
    assert ran == 1
    assert step["tool_calls"][0]["arguments"] == {"tz": "UTC"}
    assert step["additional_content"] == SHAPES[shape](ACCEPTED)


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_host_row_whose_call_runs_is_stored_exactly_as_written(shape: str) -> None:
    row, _ = _record(SHAPES[shape](ACCEPTED), ACCEPTED)
    assert row["tool_calls"][0]["arguments"] == {"tz": "UTC"}
    assert row["additional_content"] == SHAPES[shape](ACCEPTED)


def test_an_item_naming_no_refused_call_beside_a_refused_one_is_stored_as_written() -> None:
    """A free-text item and an unrelated wrapper of the same row keep every
    byte, the raw text they quote included: sealing is by identity, never by
    value."""
    quoted = {"type": "custom_tool_call", "id": "ct", "call_id": "other", "input": "q " + RAW}
    wrapper = {"type": "wrapper", "content": [{"id": "x", "arguments": "{}", "call_id": "y"}]}
    content = {"output_items": [_fc(RAW), quoted, wrapper]}
    row, _ = _record(content, RAW)
    items = row["additional_content"]["output_items"]
    assert items[0]["arguments"] == SEALED
    assert items[1] == quoted
    assert items[2] == wrapper
