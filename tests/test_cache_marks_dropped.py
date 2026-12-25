"""When the harness leaves out one of its OWN cache breakpoints, it says so in a
``cache.marks_dropped`` event: once per run (the layout is laid out once per
run, as the reference does), with codes only, never prompt text. Entered where
a host enters: ``runtime.send()``, with a fake model client. Mirrors
prism-harness-ts/test/cache-marks-dropped.test.ts.
"""

from __future__ import annotations

import json
import socket
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessEvent,
    HarnessEvents,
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


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


PERSONA = "You are the confidential support persona."
PROMPT = "My secret order number is 4417"
HOST_MARK = {"provider_options": {"cache_control": {"type": "ephemeral"}}}


class Lookup:
    @property
    def name(self) -> str:
        return "lookup"

    def handle(self, args: dict[str, Any]) -> Any:
        return "Found"


class Rig:
    def __init__(
        self,
        mode: dict[str, Any] | None = None,
        provider: str = "anthropic",
        model: str = "claude-sonnet-5-5",
    ) -> None:
        self.requests: list[LlmRequest] = []
        self.seen: list[HarnessEvent] = []
        events = HarnessEvents()
        events.listen(self.seen.append)
        modes = ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "system_prompt": PERSONA,
                        "tools": ["lookup"],
                        "max_steps": 6,
                        **(mode or {}),
                    }
                },
            }
        )
        self.runtime = AgentRuntime(
            client=self._client, modes=modes, tools=ToolRegistry().register(Lookup()), events=events
        )
        directory = tempfile.mkdtemp(prefix="prism-harness-marks-dropped-")
        self._harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        self._provider = provider
        self._model = model

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        # A tool call first, then a stop: two model requests in one run.
        if len(self.requests) % 2 == 1:
            return LlmResponse(
                text="Looking it up.",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(id=f"c{len(self.requests)}", name="lookup", arguments={})],
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    def session(self) -> Session:
        session = self._harness.for_(Participant("User", 1)).session("chat")
        session.using_mode("chat").using_provider(self._provider).using_model(self._model)
        return session

    def dropped(self) -> list[dict[str, Any]]:
        return [
            HarnessEvents.to_dict(event)
            for event in self.seen
            if event.type == "cache.marks_dropped"
        ]

    def layout(self, index: int = 0) -> dict[str, Any]:
        layout = self.requests[index].layout
        assert layout is not None
        return layout


def test_is_emitted_once_per_run_with_the_layouts_codes_when_the_host_set_the_moving_mark() -> None:
    rig = Rig(HOST_MARK)
    session = rig.session()

    rig.runtime.send(session, PROMPT)

    assert len(rig.requests) == 2
    assert rig.layout()["dropped"] == [{"mark": "conversation", "reason": "host_automatic"}]
    started = [HarnessEvents.to_dict(event) for event in rig.seen if event.type == "run.started"]
    assert rig.dropped() == [
        {
            "type": "cache.marks_dropped",
            "session_key": session.key(),
            "run_id": started[0]["run_id"],
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "dropped": [{"mark": "conversation", "reason": "host_automatic"}],
        }
    ]

    # A second run drops again and says so again: one event per run.
    rig.runtime.send(session, "And again")
    assert len(rig.dropped()) == 2


def test_carries_codes_only_never_the_prompt_or_the_system_text() -> None:
    rig = Rig(HOST_MARK)

    rig.runtime.send(rig.session(), PROMPT)

    payload = json.dumps(rig.dropped())
    assert payload != "[]"
    for text in ("4417", "secret", "confidential", "Looking it up"):
        assert text not in payload


def test_is_not_emitted_for_a_run_that_drops_nothing() -> None:
    rig = Rig()

    rig.runtime.send(rig.session(), PROMPT)

    assert len(rig.requests) == 2
    assert rig.layout()["dropped"] == []
    assert rig.layout()["conversationMark"] is True
    assert rig.dropped() == []


def test_is_not_emitted_on_a_provider_the_harness_does_not_mark() -> None:
    rig = Rig(HOST_MARK, provider="openai", model="gpt-5")

    rig.runtime.send(rig.session(), PROMPT)

    assert rig.dropped() == []
