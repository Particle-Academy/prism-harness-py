"""A run lays its request out ONCE, after the offer is final, and each model
call is handed its own copy of that one layout: no step builds or projects it
a second time. A layout that cannot be built never yields a send: the client
is called zero times, nothing is recorded, and the error reaches the caller
unchanged (no catch turns it into "no layout" and sends anyway). Entered where
a host enters: ``runtime.send()``. Mirrors
prism-harness-ts/test/prompt-cache-one-layout.test.ts.
"""

from __future__ import annotations

import json
import socket
import tempfile
from collections.abc import Callable, Iterator
from typing import Any

import pytest

import prism_harness.runtime as runtime_module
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
    prompt_cache,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


class Lookup:
    @property
    def name(self) -> str:
        return "lookup"

    def handle(self, args: dict[str, Any]) -> Any:
        return "Found"


class Rig:
    def __init__(
        self, reply: Callable[[int], LlmResponse], provider_options: dict[str, Any] | None = None
    ) -> None:
        self.requests: list[LlmRequest] = []
        self._reply = reply
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": "You are the support persona.",
                        "tools": ["lookup"],
                        "max_steps": 6,
                        "provider_options": provider_options or {},
                    }
                },
            }
        )
        self.runtime = AgentRuntime(
            client=self._client, modes=modes, tools=ToolRegistry().register(Lookup())
        )
        directory = tempfile.mkdtemp(prefix="prism-harness-one-layout-")
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return self._reply(len(self.requests))

    def session(self) -> Session:
        session = self._harness.for_(Participant("User", 1)).session("chat")
        session.using_mode("chat").using_provider("anthropic").using_model("claude-sonnet-5-5")
        return session


def counting(monkeypatch: pytest.MonkeyPatch, fail: Exception | None = None) -> list[int]:
    calls: list[int] = []
    original = prompt_cache.build_prompt_layout

    def build(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        if fail is not None:
            raise fail
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "build_prompt_layout", build)
    return calls


SHAPES = ["send", "structured"]
SCHEMA: dict[str, Any] = {
    "name": "answer",
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}


def run(shape: str, rig: Rig, session: Session) -> None:
    """One turn through the entry point a host uses for that shape (this port has no streaming entry)."""
    if shape == "send":
        rig.runtime.send(session, "Hello")
    else:
        rig.runtime.send_structured(session, "Hello", SCHEMA)


def final_for(shape: str) -> LlmResponse:
    if shape == "structured":
        return LlmResponse(text='{"ok":true}', finish_reason="stop", structured={"ok": True})
    return LlmResponse(text="Done.", finish_reason="stop")


def calling(call: int) -> LlmResponse:
    return LlmResponse(
        text="",
        finish_reason="tool_calls",
        tool_calls=[LlmToolCall(id=f"c{call}", name="lookup", arguments={})],
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_builds_the_layout_once_for_a_run_of_three_model_calls_and_hands_each_call_one_copy(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    calls = counting(monkeypatch)
    rig = Rig(lambda call: calling(call) if call < 3 else final_for(shape))
    run(shape, rig, rig.session())

    assert len(rig.requests) == 3
    assert len(calls) == 1
    first = json.dumps(rig.requests[0].layout)
    assert [json.dumps(request.layout) for request in rig.requests] == [first, first, first]
    assert len({id(request.layout) for request in rig.requests}) == 3


@pytest.mark.parametrize("shape", SHAPES)
def test_a_layout_that_throws_while_being_built_sends_nothing_records_nothing_and_the_error_surfaces(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    failure = RuntimeError("layout could not be built")
    calls = counting(monkeypatch, failure)
    rig = Rig(lambda _call: final_for(shape))
    session = rig.session()

    with pytest.raises(RuntimeError) as raised:
        run(shape, rig, session)

    assert raised.value is failure
    assert len(calls) == 1
    assert rig.requests == []
    assert [m for m in session.thread().messages() if m.message.get("type") == "assistant"] == []


@pytest.mark.parametrize("shape", SHAPES)
def test_the_host_mark_count_comes_from_the_request_options_themselves_with_no_second_layout(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    # tool_result_cache_type and a top-level cache_control: the two marks the
    # reader can see, both counted; the harness gives up its own moving mark.
    calls = counting(monkeypatch)
    rig = Rig(
        lambda call: calling(call) if call == 1 else final_for(shape),
        {"tool_result_cache_type": "ephemeral", "cache_control": {"type": "ephemeral"}},
    )
    run(shape, rig, rig.session())

    assert len(calls) == 1
    assert len(rig.requests) == 2
    for request in rig.requests:
        assert request.layout is not None
        assert request.layout["conversationMark"] is False
        assert request.layout["dropped"] == [{"mark": "conversation", "reason": "host_automatic"}]
