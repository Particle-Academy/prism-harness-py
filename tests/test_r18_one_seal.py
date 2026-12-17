"""A step is sealed once, and what is checked is what is stored.

The row a step is stored as (:func:`as_ran`) is a fixed point: sealing a
sealed row changes nothing, so a reader, a host copy of the step or the
thread's own write never takes a call differently from the step that ran.
That holds for a usable call and a refused one whose provider items cross
identities (an item naming one by ``id`` and the other by ``call_id``).

And the runtime decides on the sealed row: a call the stored row records as
unusable (its provider item carries arguments that cannot be used) never
runs, and gets the outcome an unusable call gets.
"""

from __future__ import annotations

import copy
import json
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
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD, as_ran

RAW = 'ZQXRAW{"a": '
USABLE = '{"a": 1}'
CALLS: list[dict[str, Any]] = [
    {"id": "v", "result_id": "rv", "name": "t", "arguments": USABLE},
    {"id": "m", "result_id": "rm", "name": "t", "arguments": RAW},
]

CROSSED: dict[str, dict[str, Any]] = {
    "id-v-call_id-rm": {
        "output_items": [{"type": "function_call", "id": "v", "call_id": "rm", "arguments": USABLE}]
    },
    "id-m-call_id-rv": {
        "output_items": [{"type": "function_call", "id": "m", "call_id": "rv", "arguments": USABLE}]
    },
    "block-rm-and-block-v": {
        "content_blocks": [
            {"type": "tool_use", "id": "rm", "input": {"a": 1}},
            {"type": "tool_use", "id": "v", "input": {"a": 1}},
        ]
    },
    "both-lists": {
        "output_items": [{"type": "function_call", "id": "m", "call_id": "rv", "arguments": USABLE}],
        "content_blocks": [
            {"type": "tool_use", "id": "rm", "input": {"a": 1}},
            {"type": "tool_use", "id": "v", "input": {"a": 1}},
        ],
    },
    "item-names-v-raw": {
        "output_items": [{"type": "function_call", "call_id": "rv", "arguments": RAW}]
    },
    "marker-in-item-naming-v-only": {
        "output_items": [
            {"type": "function_call", "call_id": "rv", "arguments": UNUSABLE_ARGUMENTS_RECORD}
        ]
    },
    "function-entry-crossed": {
        "tool_calls": [{"type": "function", "id": "rm", "function": {"arguments": USABLE}}]
    },
}


def _row(content: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": copy.deepcopy(CALLS),
        "additional_content": copy.deepcopy(content),
    }


@pytest.mark.parametrize("content", list(CROSSED.values()), ids=list(CROSSED))
def test_sealing_a_sealed_row_changes_nothing(content: dict[str, Any]) -> None:
    once = as_ran(_row(content))
    assert as_ran(copy.deepcopy(once)) == once


def test_a_usable_call_sharing_a_crossed_item_with_a_refused_one_stays_usable() -> None:
    """The item names the refused call too, so it is sealed to the marker;
    the usable call keeps what it ran with, on every pass."""
    for content in (CROSSED["id-v-call_id-rm"], CROSSED["id-m-call_id-rv"]):
        once = as_ran(_row(content))
        twice = as_ran(copy.deepcopy(once))
        for row in (once, twice):
            v = row["tool_calls"][0]
            assert v["arguments"] == {"a": 1}
            assert "arguments_malformed" not in v
            assert row["tool_calls"][1]["arguments_malformed"] is True


def _run(
    calls: list[LlmToolCall], content: dict[str, Any]
) -> tuple[list[str], dict[str, Any], list[dict[str, Any]]]:
    directory = tempfile.mkdtemp(prefix="prism-one-seal-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = (
        harness.for_(Participant("User", 1))
        .session("one-seal")
        .using_mode("chat")
        .using_provider("openai")
        .using_model("m")
    )
    responses = [
        LlmResponse(
            text="", finish_reason="tool_calls", tool_calls=calls, additional_content=content
        ),
        LlmResponse(text="done", finish_reason="stop"),
    ]
    ran: list[str] = []

    def client(request: LlmRequest) -> LlmResponse:
        return responses.pop(0)

    class Tool:
        name = "t"

        def handle(self, args: dict[str, Any]) -> str:
            ran.append(json.dumps(args, sort_keys=True))
            return "ok"

    runtime = AgentRuntime(
        client=client,
        tools=ToolRegistry().register(Tool()),
        modes=ModeRegistry(
            {
                "default": "chat",
                "modes": {"chat": {"tools": ["t"], "max_steps": 4, "requires_approval": []}},
            }
        ),
    )
    runtime.send(session, "go")
    rows = [record.message for record in session.thread().messages()]
    step: dict[str, Any] = next(
        row for row in rows if row.get("type") == "assistant" and row.get("tool_calls")
    )
    results: list[dict[str, Any]] = [
        entry for row in rows if row.get("type") == "tool_result" for entry in row["tool_results"]
    ]
    return ran, step, results


def test_a_call_its_provider_item_marks_unusable_never_runs() -> None:
    ran, step, results = _run(
        [LlmToolCall("v", "t", USABLE, "rv")],  # type: ignore[arg-type]
        CROSSED["item-names-v-raw"],
    )
    assert step["tool_calls"][0]["arguments_malformed"] is True
    assert ran == []
    assert [entry["result"] for entry in results] == [
        "Not run: the arguments for t are not a JSON object."
    ]
    assert as_ran(copy.deepcopy(step)) == step


@pytest.mark.parametrize("name", ["id-v-call_id-rm", "id-m-call_id-rv", "both-lists"])
def test_the_usable_call_of_a_crossed_step_runs_once_as_stored(name: str) -> None:
    ran, step, results = _run(
        [
            LlmToolCall("v", "t", USABLE, "rv"),  # type: ignore[arg-type]
            LlmToolCall("m", "t", RAW, "rm"),  # type: ignore[arg-type]
        ],
        CROSSED[name],
    )
    assert ran == ['{"a": 1}']
    assert step["tool_calls"][0]["arguments"] == {"a": 1}
    assert step["tool_calls"][1]["arguments_malformed"] is True
    assert as_ran(copy.deepcopy(step)) == step
    assert sorted(entry["tool_call_id"] for entry in results) == ["m", "v"]
