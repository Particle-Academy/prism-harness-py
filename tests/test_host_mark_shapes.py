"""A host's ``cache_control`` option is read by its shape, whatever value type
holds it and whatever the provider is called: a Mapping subclass or a
dataclass holding a mark is seen and counted exactly as a dict is, by the
sensitive refusal and by the four-mark count. Entered at a send. Mirrors
prism-harness-ts/test/host-mark-shapes.test.ts."""

from __future__ import annotations

import socket
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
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


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


class MarkMapping(Mapping[str, Any]):
    """A read-only Mapping that is not a dict."""

    def __init__(self, **items: Any) -> None:
        self._items = dict(items)

    def __getitem__(self, key: str) -> Any:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


@dataclass(frozen=True)
class CacheMark:
    type: str = "ephemeral"


SHAPES: dict[str, Callable[[], Any]] = {
    "a dict": lambda: {"type": "ephemeral"},
    "a Mapping subclass": lambda: MarkMapping(type="ephemeral"),
    "a dataclass": CacheMark,
}


class Rig:
    def __init__(self, mode: dict[str, Any], provider: str = "anthropic") -> None:
        self.requests: list[LlmRequest] = []
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {"chat": {"system_prompt": "P", "tools": [], "max_steps": 2, **mode}},
            }
        )
        self.runtime = AgentRuntime(client=self._client, modes=modes, tools=ToolRegistry())
        directory = tempfile.mkdtemp(prefix="prism-harness-mark-shapes-")
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        self._provider = provider

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return LlmResponse(text="Done.", finish_reason="stop")

    def send(self) -> str:
        session = self._harness.for_(Participant("User", 1)).session("chat")
        session.using_mode("chat").using_provider(self._provider).using_model("claude-sonnet-5-5")
        try:
            self.runtime.send(session, "Hi")
        except HarnessError as error:
            return str(error.code.value if hasattr(error.code, "value") else error.code)
        return "ok"


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_sensitive_mode_refuses_the_mark_before_any_request(shape: str) -> None:
    rig = Rig({"sensitive": True, "provider_options": {"cache_control": SHAPES[shape]()}})
    assert rig.send() == "cache_policy_widened"
    assert rig.requests == []


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_mark_is_counted_as_the_hosts_moving_mark(shape: str) -> None:
    rig = Rig({"provider_options": {"cache_control": SHAPES[shape]()}})
    assert rig.send() == "ok"
    layout = rig.requests[0].layout
    assert layout is not None
    assert layout["dropped"] == [{"mark": "conversation", "reason": "host_automatic"}]


def test_the_sensitive_refusal_does_not_depend_on_the_provider_name() -> None:
    rig = Rig(
        {"sensitive": True, "provider_options": {"cache_control": {"type": "ephemeral"}}},
        provider="my-claude",
    )
    assert rig.send() == "cache_policy_widened"
    assert rig.requests == []
