"""A host value that cannot be stored as JSON is refused where it enters.

A row passed to ``thread().record``, or a model client's tool-call field,
holding a value strict JSON cannot carry (an object, a set, bytes, a cycle,
NaN or Infinity) raises ``HarnessError`` coded ``unserialisable_value``,
which is also a ``TypeError``, with one fixed message and nothing written.
A model client's tool-call ARGUMENTS that cannot be stored are the one
exception: the call is stored as unusable and never runs.
"""

from __future__ import annotations

import copy
import json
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
)
from prism_harness.failures import harness_code

MESSAGE = "A value in this message cannot be stored as JSON, so the message was not recorded."
MODES = ModeRegistry(
    {"default": "m", "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": []}}}
)


def _cycle() -> Any:
    looped: dict[str, Any] = {"a": 1}
    looped["self"] = looped
    return looped


VALUES: dict[str, Any] = {
    "object": lambda: object(),
    "set": lambda: {"a"},
    "bytes": lambda: b"a",
    "cycle": _cycle,
    "nan": lambda: float("nan"),
    "infinity": lambda: float("inf"),
    "minus-infinity": lambda: float("-inf"),
}


def _world(replies: list[LlmResponse]) -> tuple[Any, AgentRuntime, dict[str, int], str]:
    counts: dict[str, int] = {}
    tools = ToolRegistry().register(CountingTool("free", counts))

    def client(request: LlmRequest) -> LlmResponse:
        return replies.pop(0) if replies else LlmResponse(text="ok", finish_reason="stop")

    runtime = AgentRuntime(client=client, modes=MODES, tools=tools)
    directory = tempfile.mkdtemp(prefix="prism-unserialisable-")
    harness = PrismHarness(
        drivers={"f": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "f", "durable": "f"},
        runtime=runtime,
    )
    return harness, runtime, counts, directory


def _session(harness: Any) -> Any:
    return (
        harness.for_(Participant("User", 1))
        .session("p")
        .using_mode("m")
        .using_provider("openai")
        .using_model("x")
    )


def _refused(error: pytest.ExceptionInfo[Any]) -> None:
    assert isinstance(error.value, HarnessError)
    assert isinstance(error.value, TypeError)
    assert harness_code(error.value) == "unserialisable_value"
    assert str(error.value) == MESSAGE


ROWS: dict[str, Any] = {
    "tool-result": lambda value: {
        "type": "tool_result",
        "tool_results": [{"tool_call_id": "c1", "tool_name": "free", "args": {}, "result": value}],
    },
    "user-content": lambda value: {"type": "user", "content": "hi", "extra": value},
    "tool-call-arguments": lambda value: {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "name": "free", "arguments": {"v": value}}],
    },
}


@pytest.mark.parametrize("row", list(ROWS))
@pytest.mark.parametrize("value", list(VALUES))
def test_a_host_row_holding_a_value_json_cannot_store_is_refused(row: str, value: str) -> None:
    harness, runtime, _, _ = _world([])
    runtime.send(_session(harness), "hi")
    thread = _session(harness).thread()
    before = copy.deepcopy(thread._store.get(thread._key))

    with pytest.raises(TypeError) as error:
        _session(harness).thread().record([ROWS[row](VALUES[value]())])

    _refused(error)
    assert thread._store.get(thread._key) == before


# An id-like field that is not an exact str (a set included) is refused
# inconsistent_host_value: test_r18_exact_str_ids.py.
@pytest.mark.parametrize("field", ["reasoning_summary"])
def test_a_client_tool_call_field_json_cannot_store_is_refused(field: str) -> None:
    bad: Any = [float("nan")]
    fields: dict[str, Any] = {"id": "c1", "name": "free", "arguments": {}, field: bad}
    call = LlmToolCall(**fields)
    harness, runtime, counts, _ = _world(
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=[call])]
    )

    with pytest.raises(TypeError) as error:
        runtime.send(_session(harness), "go")

    _refused(error)
    assert counts == {}


@pytest.mark.parametrize("value", ["nan", "infinity"])
def test_client_arguments_json_cannot_store_are_stored_unusable_and_never_run(value: str) -> None:
    harness, runtime, counts, directory = _world(
        [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "free", {"v": VALUES[value]()})],
            )
        ]
    )
    runtime.send(_session(harness), "go")

    assert counts == {}
    step = next(
        entry.message
        for entry in _session(harness).thread().messages()
        if entry.message.get("tool_calls")
    )
    assert step["tool_calls"][0]["arguments_malformed"] is True
    for path in __import__("pathlib").Path(directory).rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert "NaN" not in text and "Infinity" not in text
            json.loads(text) if text.startswith("{") else None
