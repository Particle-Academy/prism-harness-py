"""A reply whose later call ends the run with an error keeps the results of the calls before it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_runtime import EchoTool, a_session, once

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.stores.file import FileSessionStore

TWO = {"system_prompt": "Be brief.", "tools": ["echo", "refusing"], "max_steps": 4}
ASKING = {**TWO, "requires_approval": ["echo"]}
MODES = ModeRegistry({"default": "chat", "modes": {"chat": TWO, "asking": ASKING}})


class Refusing:
    name = "refusing"

    def handle(self, args: dict[str, Any]) -> Any:
        raise HarnessError.call_not_authorized("refusing")


@pytest.mark.parametrize(
    ("second", "code"),
    [("nowhere", "tool_not_available"), ("refusing", "call_not_authorized")],
)
def test_the_result_is_stored_and_the_model_reads_it(second: str, code: str) -> None:
    session, ran, requests = a_session(), list[str](), list[LlmRequest]()
    calls = [LlmToolCall("c1", "echo", {"value": "x"}), LlmToolCall("c2", second, {})]
    tools = ToolRegistry().register(EchoTool(lambda: ran.append("echo"))).register(Refusing())
    runtime = AgentRuntime(client=once(calls, requests), modes=MODES, tools=tools)
    with pytest.raises(HarnessError) as ended:
        runtime.send(session, "go")
    assert ended.value.code == code
    runtime.send(session, "next")
    read = {
        entry["tool_call_id"]: entry["result"]
        for row in requests[-1].messages
        for entry in row.get("tool_results", [])
    }
    assert read["c1"] == "echoed:x"
    assert ran == ["echo"]


class FailingStore(FileSessionStore):
    """Its next ``fails`` reads end with an error that says which one it was."""

    fails = 0
    failed = 0

    def get(self, key: str) -> dict[str, Any] | None:
        if self.fails:
            self.fails, self.failed = self.fails - 1, self.failed + 1
            raise OSError(f"read {self.failed} failed")
        return super().get(key)


class Case:
    """Two calls of one reply, with a store that fails once the first one has run."""

    def __init__(self, folder: Path, mode: str, fails: int, second: str = "echo") -> None:
        self.store, self.ran, self.requests = FailingStore(folder), 0, list[LlmRequest]()
        harness = PrismHarness(
            drivers={"files": lambda: self.store},
            stores={"ephemeral": "files", "durable": "files"},
        )
        self.session: Session = harness.for_(Participant("User", 1)).session("support")
        self.session.using_mode(mode).using_provider("anthropic").using_model("claude-sonnet-5-5")

        def break_the_store() -> None:
            self.ran += 1
            if self.ran == 1 and second == "echo":
                self.store.fails = fails

        case = self

        class RefusingThenBroken(Refusing):
            def handle(self, args: dict[str, Any]) -> Any:
                case.store.fails = fails
                return super().handle(args)

        calls = [LlmToolCall("c1", "echo", {"value": "x"}), LlmToolCall("c2", second, {"value": 2})]
        tools = ToolRegistry().register(EchoTool(break_the_store)).register(RefusingThenBroken())
        self.runtime = AgentRuntime(client=once(calls, self.requests), modes=MODES, tools=tools)

    def read(self) -> dict[str, str]:
        self.store.fails = 0
        self.runtime.send(self.session, "next")
        rows = self.requests[-1].messages
        return {e["tool_call_id"]: e["result"] for r in rows for e in r.get("tool_results", [])}


def test_a_store_that_fails_between_two_calls(tmp_path: Path) -> None:
    case = Case(tmp_path, "chat", 1)
    with pytest.raises(OSError, match="read 1 failed"):
        case.runtime.send(case.session, "go")
    read = case.read()
    assert case.ran == 1
    assert read == {"c1": "echoed:x", "c2": "Not run: the call could not be started."}


def test_a_store_that_fails_between_two_approved_calls(tmp_path: Path) -> None:
    case = Case(tmp_path, "asking", 1)
    for pending in case.runtime.send(case.session, "go").pending_approvals:
        record_approval(case.session, pending.id, True)
    with pytest.raises(OSError, match="read 1 failed"):
        case.runtime.send(case.session, "")
    assert case.ran == 1
    # The call that was not reached keeps its yes, and runs now.
    assert case.read() == {"c1": "echoed:x", "c2": "echoed:2"}
    assert case.ran == 2


@pytest.mark.parametrize("mode", ["chat", "asking"])
def test_the_first_error_is_the_one_raised_when_the_store_stays_broken(
    tmp_path: Path, mode: str
) -> None:
    case = Case(tmp_path, mode, 99)
    with pytest.raises(OSError, match="read 1 failed"):
        for pending in case.runtime.send(case.session, "go").pending_approvals:
            record_approval(case.session, pending.id, True)
        case.runtime.send(case.session, "")
    assert (case.ran, case.store.failed > 1) == (1, True)


def test_the_error_of_a_tool_is_raised_when_the_store_breaks_as_well(tmp_path: Path) -> None:
    case = Case(tmp_path, "chat", 99, "refusing")
    with pytest.raises(HarnessError) as ended:
        case.runtime.send(case.session, "go")
    assert (ended.value.code, case.store.failed > 1) == ("call_not_authorized", True)
