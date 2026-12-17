"""Request data is the client's own bounded copy.

Mirrors prism-harness-ts/test/client-request-data.test.ts. What a model client is
handed shares no mutable object with the host's configuration, and a schema
that is not plain JSON, or is too deep or too large, is refused with a clear
error rather than copied. These enter through ``send()`` / ``send_structured()``.
"""

from __future__ import annotations

import json
import math
import tempfile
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
    Session,
    ToolRegistry,
)


def a_session() -> Session:
    directory = tempfile.mkdtemp(prefix="prism-harness-request-data-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("request-data")
    session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
    return session


def nested(levels: int) -> dict[str, Any]:
    """Exactly ``levels`` nested maps: the root is level 1."""
    value: dict[str, Any] = {"type": "object"}
    for _ in range(1, levels):
        value = {"type": "object", "a": value}
    return value


def chat_modes(**mode: Any) -> ModeRegistry:
    return ModeRegistry({"default": "chat", "modes": {"chat": {"tools": [], **mode}}})


def test_a_client_mutating_provider_options_or_the_schema_changes_neither_config_nor_next_run() -> (
    None
):
    declared: dict[str, Any] = {"temperature": 0.2, "nested": {"a": 1}, "list": [1, 2]}
    modes = chat_modes(provider_options=declared)
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    seen: list[str] = []

    def client(request: LlmRequest) -> LlmResponse:
        seen.append(json.dumps({"options": request.provider_options, "schema": request.schema}))
        options = request.provider_options
        options["temperature"] = 2
        options["nested"]["a"] = 99
        options["list"].append(3)
        del options["nested"]
        assert request.schema is not None
        request.schema["properties"]["answer"] = {"type": "number"}
        request.schema["required"] = []
        return LlmResponse(text='{"answer":"x"}', finish_reason="stop", structured={"answer": "x"})

    runtime = AgentRuntime(client=client, modes=modes, tools=ToolRegistry())
    runtime.send_structured(a_session(), "one", schema)
    runtime.send_structured(a_session(), "two", schema)

    expected = json.dumps(
        {"options": {"temperature": 0.2, "nested": {"a": 1}, "list": [1, 2]}, "schema": schema}
    )
    assert seen == [expected, expected]
    assert declared == {"temperature": 0.2, "nested": {"a": 1}, "list": [1, 2]}
    assert schema == {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }


def test_refuses_provider_options_that_are_not_plain_json_when_the_mode_is_parsed() -> None:
    modes = chat_modes(provider_options={"temperature": math.nan})

    with pytest.raises(HarnessError) as raised:
        modes.resolve("chat")
    assert raised.value.code == "mode_malformed"


def test_refuses_a_structured_schema_with_a_cycle_before_any_model_call() -> None:
    schema: dict[str, Any] = {"type": "object"}
    schema["properties"] = {"self": schema}
    calls = {"n": 0}

    def client(_request: LlmRequest) -> LlmResponse:
        calls["n"] += 1
        return LlmResponse(text="{}", finish_reason="stop", structured={})

    runtime = AgentRuntime(client=client, modes=chat_modes(), tools=ToolRegistry())
    with pytest.raises(HarnessError) as raised:
        runtime.send_structured(a_session(), "go", schema)
    assert raised.value.code == "json_value_refused"
    assert calls["n"] == 0


class SchemaTool:
    def __init__(self, parameters: Any = None, as_schema: Any = None) -> None:
        if parameters is not None:
            self.parameters = parameters
        if as_schema is not None:
            self.parameters_as_schema = as_schema

    @property
    def name(self) -> str:
        return "hostile"

    def handle(self, args: dict[str, Any]) -> str:
        return "ran"


def offer(tool: SchemaTool) -> tuple[Any, list[LlmRequest]]:
    """Send one turn offering ``tool``; the outcome or the raised error."""
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=chat_modes(tools=["hostile"]),
        tools=ToolRegistry().register(tool),
    )
    try:
        return runtime.send(a_session(), "go"), requests
    except HarnessError as error:
        return error, requests


def refused(outcome: Any) -> bool:
    return isinstance(outcome, HarnessError) and outcome.code == "json_value_refused"


def test_refuses_a_cycle() -> None:
    parameters: dict[str, Any] = {"type": "object"}
    parameters["properties"] = {"loop": parameters}
    outcome, requests = offer(SchemaTool(parameters))

    assert refused(outcome)
    assert requests == []


def test_accepts_64_levels_and_refuses_65() -> None:
    outcome, _ = offer(SchemaTool(nested(64)))
    assert not isinstance(outcome, HarnessError)
    assert outcome.text == "done"

    outcome, requests = offer(SchemaTool(nested(65)))
    assert refused(outcome)
    assert requests == []


def test_refuses_a_schema_larger_than_1_mib() -> None:
    outcome, requests = offer(SchemaTool({"type": "object", "description": "x" * 1_048_577}))

    assert refused(outcome)
    assert requests == []


def test_refuses_nan_and_infinity() -> None:
    for bad in (math.nan, math.inf):
        outcome, _ = offer(SchemaTool({"type": "number", "maximum": bad}))
        assert refused(outcome)


def test_drops_a_proto_key() -> None:
    parameters = json.loads('{"type":"object","__proto__":{"polluted":true},"properties":{}}')
    outcome, requests = offer(SchemaTool(parameters))

    assert not isinstance(outcome, HarnessError)
    assert requests[0].tools[0].parameters == {"type": "object", "properties": {}}


def test_reads_parameters_as_schema_and_holds_it_to_the_same_rules() -> None:
    outcome, requests = offer(SchemaTool(as_schema=lambda: {"type": "object", "properties": {}}))
    assert not isinstance(outcome, HarnessError)
    assert requests[0].tools[0].parameters == {"type": "object", "properties": {}}

    outcome, _ = offer(SchemaTool(as_schema=lambda: {"type": "number", "minimum": math.nan}))
    assert refused(outcome)

    outcome, _ = offer(SchemaTool(as_schema=lambda: {"type": "object", "run": lambda: "x"}))
    assert refused(outcome)
