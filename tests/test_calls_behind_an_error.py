"""What the calls of a step read when one of them ends the run with an error.

A call behind it was never tried and reads that it did not start. One that a person
approved, or that still waits for a person, gets no outcome: its answer stays and the
next turn carries it out. What ran is read first.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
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
    Session,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)

NOT_STARTED = "Not run: the call could not be started."
MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


class Store(FileSessionStore):
    """Fails once at the write of a start: before the write, or after it."""

    fails: str | None = None

    def _write(self, key: str, payload: dict[str, Any], write: Callable[[], Any]) -> Any:
        rows = payload.get("messages") or [{}]
        if self.fails is None or "harness_started" not in rows[-1].get("message", {}):
            return write()
        when, self.fails = self.fails, None
        if when == "after":
            write()
        raise OSError("store down")

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._write(key, payload, lambda: super(Store, self).put(key, payload, ttl_seconds))

    def put_if_lease(self, key: str, payload: dict[str, Any], *args: Any, **kwargs: Any) -> bool:
        wrote: bool = self._write(
            key, payload, lambda: super(Store, self).put_if_lease(key, payload, *args, **kwargs)
        )
        return wrote


class Chat:
    """One reply that calls ``names``; ``asks`` are the tools a person is asked about."""

    def __init__(self, folder: Path, names: list[str], asks: list[str]) -> None:
        self.ran: list[str] = []
        self.requests: list[LlmRequest] = []
        self.raises: str | None = None
        self.store = Store(folder)
        harness = PrismHarness(
            drivers={"files": lambda: self.store},
            stores={"ephemeral": "files", "durable": "files"},
        )
        self.session: Session = harness.for_(Participant("User", 1)).session("support")
        chat = self

        class Tool:
            def __init__(self, name: str) -> None:
                self.name = name

            def handle(self, _args: dict[str, Any]) -> str:
                chat.ran.append(self.name)
                return f"{self.name} done"

        tools = ToolRegistry()
        for name in names:
            tools.register(Tool(name))

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            if len(self.requests) > 1:
                return LlmResponse(text="done", finish_reason="stop")
            calls = [LlmToolCall(f"c_{name}", name, {}) for name in names]
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

        mode = {"tools": names, "requires_approval": asks, "max_steps": 6}
        self.runtime = AgentRuntime(
            client=client,
            modes=ModeRegistry({"default": "chat", "modes": {"chat": mode}}),
            tools=tools,
            authorizer=ToolAuthorizer(enabled=True, offer=lambda *_: True, call=self._allows),
        )

    def _allows(self, _session: Session, tool: Any, _arguments: dict[str, Any]) -> bool:
        if tool.name == self.raises:
            raise RuntimeError(f"no answer about {tool.name}")
        return True

    def ends_with(self, prompt: str, said: str) -> None:
        with pytest.raises((RuntimeError, OSError), match=said):
            self.runtime.send(self.session, prompt)

    def questions(self) -> dict[str, str]:
        """Each question, by the tool it is about."""
        found: dict[str, str] = {}
        for entry in self.session.thread().messages():
            for request in entry.message.get("tool_approval_requests") or []:
                found[request["tool_call_id"].removeprefix("c_")] = request["approval_id"]
        return found

    def stored(self) -> dict[str, str]:
        return {
            entry["tool_name"]: entry["result"]
            for row in self.session.thread().messages()
            for entry in row.message.get("tool_results") or []
        }

    def reads(self, prompt: str = "") -> dict[str, str]:
        """What the model reads of its calls in the next turn."""
        self.runtime.send(self.session, prompt)
        return {
            entry["tool_name"]: entry["result"]
            for row in self.requests[-1].messages
            for entry in row.get("tool_results") or []
        }


def test_an_approved_call_behind_an_error_keeps_its_yes_and_runs_in_the_next_turn(
    tmp_path: Path,
) -> None:
    chat = Chat(tmp_path, ["pay", "ship"], ["pay", "ship"])
    chat.runtime.send(chat.session, "go")
    for approval in chat.questions().values():
        record_approval(chat.session, approval, True)

    chat.raises = "pay"
    chat.ends_with("", "no answer about pay")

    assert chat.ran == []
    assert chat.stored() == {}
    chat.raises = None
    assert chat.reads() == {"pay": "pay done", "ship": "ship done"}
    assert chat.ran == ["pay", "ship"]
    chat.reads()
    assert chat.ran == ["pay", "ship"]


def test_a_call_that_waits_for_a_person_behind_an_error_gets_no_outcome(tmp_path: Path) -> None:
    chat = Chat(tmp_path, ["look", "pay", "mail"], ["pay"])
    chat.raises = "look"

    chat.ends_with("go", "no answer about look")

    assert chat.ran == []
    assert chat.stored() == {"look": NOT_STARTED, "mail": NOT_STARTED}
    chat.raises = None
    record_approval(chat.session, chat.questions()["pay"], True)
    assert chat.reads()["pay"] == "pay done"
    assert chat.ran == ["pay"]
    chat.reads()
    assert chat.ran == ["pay"]


@pytest.mark.parametrize(("when", "said"), [("before", NOT_STARTED), ("after", MAY_HAVE_RUN)])
def test_a_start_whose_write_raised_is_judged_by_what_is_stored(
    tmp_path: Path, when: str, said: str
) -> None:
    chat = Chat(tmp_path, ["look", "mail"], [])
    chat.store.fails = when

    chat.ends_with("go", "store down")

    assert chat.ran == []
    assert chat.reads("next") == {"look": said, "mail": NOT_STARTED}
    assert chat.ran == []
    assert chat.stored().get("look") == (NOT_STARTED if when == "before" else None)


def test_a_result_another_worker_stored_for_a_call_behind_an_error_stays(tmp_path: Path) -> None:
    chat = Chat(tmp_path, ["look", "mail"], [])
    allows = chat._allows

    def meanwhile(session: Session, tool: Any, arguments: dict[str, Any]) -> bool:
        entry = {"tool_call_id": "c_mail", "tool_name": "mail", "args": {}, "result": "sent"}
        session.thread().record([{"type": "tool_result", "tool_results": [entry]}])
        return allows(session, tool, arguments)

    chat.runtime._authorizer = ToolAuthorizer(enabled=True, offer=lambda *_: True, call=meanwhile)
    chat.raises = "look"

    chat.ends_with("go", "no answer about look")

    assert chat.ran == []
    assert chat.stored() == {"mail": "sent", "look": NOT_STARTED}
    assert chat.reads("next") == {"look": NOT_STARTED, "mail": "sent"}
