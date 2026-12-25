"""The plain JSON boundary cases both ports agree on.

Mirrors prism-harness-ts/test/plain-json-vectors.test.ts, from a vector file
vendored byte-identically into both repositories. Each case is a tool's schema,
offered through ``send()``: accepted ones reach the client as exactly the
expected compact JSON; refused ones stop the run with ``json_value_refused``
before any model call.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
)

VECTORS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "plain-json-vectors.json").read_text(encoding="utf-8")
)["cases"]


def build(spec: dict[str, Any]) -> Any:
    kind = spec["kind"]
    if kind == "nest_object":
        value: Any = {}
        for _ in range(spec["levels"] - 1):
            value = {"a": value}
        return value
    if kind == "nest_array":
        inner: Any = []
        for _ in range(spec["levels"] - 2):
            inner = [inner]
        return {"a": inner}
    if kind == "sized_string":
        return {"k": "x" * (spec["bytes"] - 8)}
    if kind == "sized_list":
        return {"k": [1] * ((spec["bytes"] - 7) // 2)}
    if kind == "json":
        return json.loads(spec["text"])
    raise ValueError(f"unknown vector kind {kind}")


def compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


class VectorTool:
    def __init__(self, parameters: Any) -> None:
        self.parameters = parameters

    @property
    def name(self) -> str:
        return "vector"

    def handle(self, args: dict[str, Any]) -> str:
        return "ran"


@pytest.mark.parametrize("vector", VECTORS, ids=[vector["name"] for vector in VECTORS])
def test_vector(vector: dict[str, Any]) -> None:
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    directory = tempfile.mkdtemp(prefix="prism-harness-vectors-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("vectors")
    session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
    runtime = AgentRuntime(
        client=client,
        modes=ModeRegistry({"default": "chat", "modes": {"chat": {"tools": ["vector"]}}}),
        tools=ToolRegistry().register(VectorTool(build(vector["build"]))),
    )

    if vector["outcome"] == "refused":
        with pytest.raises(HarnessError) as raised:
            runtime.send(session, "go")
        assert raised.value.code == "json_value_refused"
        assert requests == []
        return

    runtime.send(session, "go")
    copied = compact(requests[0].tools[0].parameters)
    assert copied == vector.get("expect", compact(build(vector["build"])))
    assert len(copied.encode("utf-8")) == vector["bytes"]
