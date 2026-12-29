"""A run that was cancelled, or whose time is over, starts no approved call.

The approval stays stored, and a later run starts the call once. The model is
scripted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from prism_harness import (
    AgentResponse,
    AgentRuntime,
    Durability,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    ToolRegistry,
    record_approval,
)

MODES = ModeRegistry(
    {
        "default": "guarded",
        "modes": {
            "guarded": {
                "system_prompt": "Careful.",
                "tools": ["pay", "ship"],
                "max_steps": 4,
                "requires_approval": ["pay", "ship"],
            }
        },
    }
)


class Store(MemorySessionStore):
    """Tells a test that a lock was got, before what needs it runs. One test, one process:
    memory is durable enough."""

    def __init__(self) -> None:
        super().__init__()
        self.locked: Callable[[str], object] = lambda key: None

    def durability(self) -> Durability:
        return Durability.DURABLE

    def with_lock(
        self,
        key: str,
        callback: Callable[[], Any],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> Any:
        def run() -> Any:
            self.locked(key)
            return callback()

        return super().with_lock(key, run, ttl_seconds, wait_seconds)


class Tool:
    def __init__(self, name: str, app: App) -> None:
        self.name = name
        self._app = app

    def handle(self, args: dict[str, Any]) -> str:
        self._app.ran.append(self.name)
        self._app.while_running()
        return f"{self.name} done"


class App:
    """One conversation in which a person was asked about ``calls`` and answered."""

    def __init__(self, calls: list[str], approved: bool = True) -> None:
        self.ran: list[str] = []
        self.asked: list[LlmRequest] = []
        self.while_running: Callable[[], object] = lambda: None
        self.store = Store()
        harness = PrismHarness(
            drivers={"memory": lambda: self.store},
            stores={"ephemeral": "memory", "durable": "memory"},
        )
        self.session: Session = harness.for_(Participant("User", 1)).session("support")
        self.session.using_provider("openai").using_model("m")
        self._calls = [LlmToolCall(f"c_{name}", name, {"n": 1}) for name in calls]
        for request in self.send("go").pending_approvals:
            record_approval(self.session, request.id, approved, None if approved else "too dear")

    def send(self, prompt: str, context: RunContext | None = None) -> AgentResponse:
        tools = ToolRegistry()
        for name in ("pay", "ship"):
            tools.register(Tool(name, self))
        runtime = AgentRuntime(client=self._client, modes=MODES, tools=tools)
        return runtime.send(self.session, prompt, context=context)

    def _client(self, request: LlmRequest) -> LlmResponse:
        self.asked.append(request)
        if len(self.asked) == 1:
            return LlmResponse(text="", finish_reason="tool_calls", tool_calls=self._calls)
        return LlmResponse(text="done", finish_reason="stop")

    def read(self) -> dict[str, str]:
        """What the model reads of each call in the last request."""
        return {
            entry["tool_name"]: entry["result"]
            for message in self.asked[-1].messages
            for entry in message.get("tool_results") or []
        }

    def prompts(self) -> list[Any]:
        rows = [entry.message for entry in self.session.thread().messages()]
        return [row["content"] for row in rows if row["type"] == "user"]


def cancelled() -> RunContext:
    context = RunContext.root("r", RunBudget(4))
    context.ledger.cancel("closed")
    return context


def out_of_time() -> RunContext:
    return RunContext.root("r", RunBudget(4, max_seconds=0))


STOPPED = pytest.mark.parametrize("context", [cancelled, out_of_time], ids=["cancelled", "time"])


@STOPPED
@pytest.mark.parametrize("prompt", ["", "and hurry"], ids=["resume", "new-message"])
def test_it_does_not_start_and_a_later_run_starts_it_once(
    context: Callable[[], RunContext], prompt: str
) -> None:
    app = App(["pay"])

    assert app.send(prompt, context()).finish_reason == "budget_exhausted"
    assert (app.ran, len(app.asked), app.prompts()) == ([], 1, ["go"])

    app.send("")
    assert (app.ran, app.read()) == (["pay"], {"pay": "pay done"})
    app.send("next")
    assert app.ran == ["pay"]


def test_the_calls_after_the_one_that_cancels_the_run_wait_for_a_later_run() -> None:
    app = App(["pay", "ship"])
    context = RunContext.root("r", RunBudget(4))
    app.while_running = context.ledger.cancel
    app.send("", context)

    assert (app.ran, len(app.asked)) == (["pay"], 1)

    app.while_running = lambda: None
    app.send("")
    assert app.ran == ["pay", "ship"]
    assert app.read() == {"pay": "pay done", "ship": "ship done"}


def test_a_run_cancelled_while_the_call_waits_for_the_thread_does_not_start_it() -> None:
    app = App(["pay"])
    context = RunContext.root("r", RunBudget(4))
    app.store.locked = lambda key: context.ledger.cancel() if key.endswith(":thread") else None
    app.send("", context)

    assert app.ran == []

    app.store.locked = lambda key: None
    app.send("")
    assert (app.ran, app.read()) == (["pay"], {"pay": "pay done"})


def test_control_a_run_that_only_has_no_steps_left_still_starts_it() -> None:
    app = App(["pay"])
    app.send("", RunContext.root("r", RunBudget(0)))

    assert (app.ran, len(app.asked)) == (["pay"], 1)


@STOPPED
def test_control_a_denied_call_of_a_stopped_run_keeps_its_reason(
    context: Callable[[], RunContext],
) -> None:
    app = App(["pay"], approved=False)
    app.send("", context())
    app.send("")

    assert (app.ran, app.read()) == ([], {"pay": "too dear"})


def test_control_a_run_nobody_stopped_starts_it() -> None:
    app = App(["pay", "ship"])
    app.send("", RunContext.root("r", RunBudget(4, max_seconds=600)))

    assert app.ran == ["pay", "ship"]
