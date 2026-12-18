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
from typing import Any, ClassVar

import pytest

from prism_harness import (
    AgentMode,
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
        return "described"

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
        modes=chat_modes(tools=["described"]),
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


# A value of a subclass is converted with its BASE type's own method, then
# checked and measured as converted, so an override never decides what is
# counted or what the client receives.


class StrWithOverride(str):
    def __str__(self) -> str:
        return "x" * 5_000_000


class KeyNamedProtoByOverride(str):
    def __eq__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__

    def __str__(self) -> str:
        return "__proto__"


class ProtoKeyUnequalByOverride(str):
    def __eq__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class FloatWithNanOverride(float):
    def __float__(self) -> float:
        return math.nan


class IntWithChangingOverride(int):
    calls = 0

    def __int__(self) -> int:
        IntWithChangingOverride.calls += 1
        return 1 if IntWithChangingOverride.calls == 1 else 10**4000


class KeyThatWritesItsMap(str):
    target: ClassVar[dict[Any, Any]] = {}

    def __str__(self) -> str:
        KeyThatWritesItsMap.target["z"] = 1
        return str.__str__(self)


def schema_of(as_schema: Any) -> Any:
    outcome, requests = offer(SchemaTool(as_schema=as_schema))
    if isinstance(outcome, HarnessError):
        return outcome
    return requests[0].tools[0].parameters


def test_a_str_subclass_value_is_copied_as_its_base_value() -> None:
    copied = schema_of(lambda: {"k": StrWithOverride("a")})

    assert copied == {"k": "a"}
    assert type(copied["k"]) is str


def test_a_str_subclass_key_is_copied_as_its_base_value() -> None:
    copied = schema_of(lambda: {KeyNamedProtoByOverride("safe"): {"polluted": True}})
    assert list(copied) == ["safe"]
    assert all(type(key) is str for key in copied)

    unequal = schema_of(
        lambda: {ProtoKeyUnequalByOverride("__proto__"): {"polluted": True}, "k": 1}
    )
    assert unequal == {"k": 1}


def test_a_float_subclass_is_copied_as_its_base_value() -> None:
    copied = schema_of(lambda: {"n": FloatWithNanOverride(1.0)})

    assert copied == {"n": 1.0}
    assert type(copied["n"]) is float


def test_an_int_subclass_is_copied_as_its_base_value() -> None:
    IntWithChangingOverride.calls = 0
    copied = schema_of(lambda: {"n": IntWithChangingOverride(1)})

    assert copied == {"n": 1}
    assert type(copied["n"]) is int


def test_an_int_too_long_to_write_is_json_value_refused() -> None:
    assert refused(schema_of(lambda: {"n": 10**5000}))


def test_a_key_cannot_mutate_the_map_while_it_is_copied() -> None:
    def build() -> dict[Any, Any]:
        target: dict[Any, Any] = {}
        KeyThatWritesItsMap.target = target
        target[KeyThatWritesItsMap("a")] = 1
        target["b"] = 2
        return target

    copied = schema_of(build)

    assert copied == {"a": 1, "b": 2}
    assert "z" not in KeyThatWritesItsMap.target


def test_a_mode_built_directly_refuses_and_copies_its_provider_options() -> None:
    with pytest.raises(HarnessError) as raised:
        AgentMode("direct", "", [], [], 1, provider_options={"t": math.nan})
    assert raised.value.code == "json_value_refused"

    declared: dict[str, Any] = {"t": {"x": 1}}
    mode = AgentMode("direct", "", [], [], 1, provider_options=declared)
    declared["t"]["x"] = 2
    assert mode.provider_options == {"t": {"x": 1}}
