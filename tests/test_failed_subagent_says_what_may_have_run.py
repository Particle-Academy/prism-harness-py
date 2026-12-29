"""What a parent reads of a subagent that failed: whether a call of it may have run.

The model is scripted. Judged on the tool's own run count and the text the
parent's tool call gets back; the application finds the class of the error on the
child's run.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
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
    RunBudget,
    RunContext,
    RunFailed,
    Session,
    SubagentResult,
    SubagentRunner,
    ToolRegistry,
    record_approval,
)

MAY_HAVE_RUN = "The [researcher] subagent failed. Calls it made may have run."
NO_CALL = "The [researcher] subagent did not run: RuntimeError."
RUN_FAILED = "RuntimeError: the run failed."


def modes(asks: bool) -> ModeRegistry:
    return ModeRegistry(
        {
            "default": "parent",
            "modes": {
                "parent": {
                    "system_prompt": "You delegate.",
                    "tools": [],
                    "max_steps": 8,
                    "subagents": {"researcher": {"mode": "child", "max_steps": 4}},
                },
                "child": {
                    "system_prompt": "You pay.",
                    "tools": ["pay"],
                    "max_steps": 4,
                    "requires_approval": ["pay"] if asks else [],
                },
            },
        }
    )


class Pay:
    name = "pay"

    def __init__(self) -> None:
        self.ran = 0

    def handle(self, args: dict[str, Any]) -> Any:
        self.ran += 1
        return "paid"


def script(*answers: LlmResponse | Exception) -> Callable[[LlmRequest], LlmResponse]:
    left = list(answers)

    def client(_: LlmRequest) -> LlmResponse:
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return client


CALLS = LlmResponse(
    text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "pay", {"to": "A"})]
)
DONE = LlmResponse(text="Done.", finish_reason="stop")
DOWN = RuntimeError("the provider is down")


class Tree:
    def __init__(
        self,
        *answers: LlmResponse | Exception,
        asks: bool = False,
        known: ModeRegistry | None = None,
    ) -> None:
        directory = tempfile.mkdtemp(prefix="prism-harness-failed-child-")
        self.harness = PrismHarness(
            drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "memory", "durable": "files"},
        )
        self.parent = self.harness.for_(Participant("User", 1)).session("support")
        self.parent.using_mode("parent").using_provider("anthropic").using_model("m")
        self.modes = modes(asks)
        self.events: list[HarnessEvent] = []
        events = HarnessEvents()
        events.listen(self.events.append)
        self.pay = Pay()
        self.subagent = self.modes.resolve("parent").subagents["researcher"]
        runtime = AgentRuntime(
            client=script(*answers),
            modes=known or self.modes,
            tools=ToolRegistry().register(self.pay),
            events=events,
        )
        self._runner = SubagentRunner(self.harness, runtime)
        self._context = RunContext.root("root", RunBudget(20))
        self.tool = self._runner.tool(self.subagent, self.parent, self._context, "root")

    def ask(self) -> str:
        return str(self.tool.handle({"task": "Pay A"}))

    def run(self) -> SubagentResult:
        return self._runner.run(self.subagent, self.parent, self._context, "root", "Pay A")

    def failures(self) -> list[tuple[str, str]]:
        return [(e.session_key, e.failure) for e in self.events if isinstance(e, RunFailed)]

    def child(self) -> Session:
        return self.harness.for_(self.parent.participant).session(
            self.subagent.scope_under(self.parent.scope)
        )


def test_a_subagent_that_failed_after_a_call_says_its_calls_may_have_run() -> None:
    tree = Tree(CALLS, DOWN)

    assert tree.ask() == MAY_HAVE_RUN
    assert tree.pay.ran == 1
    # The application finds the class of the error on the child's own run.
    run = tree.child().run()
    assert run is not None
    assert (run["status"], run["failure"]) == ("failed", RUN_FAILED)
    assert tree.failures() == [(tree.child().key(), RUN_FAILED)]


def test_a_subagent_that_failed_before_a_call_says_so() -> None:
    tree = Tree(DOWN)

    assert tree.ask() == NO_CALL
    assert tree.pay.ran == 0


def test_the_calls_of_an_earlier_subagent_are_not_counted_for_the_next() -> None:
    tree = Tree(CALLS, DONE, DOWN)

    assert tree.ask() == "Done."
    assert tree.ask() == NO_CALL
    assert tree.pay.ran == 1


@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
def test_a_call_a_person_decided_counts_when_it_ran(approved: bool) -> None:
    tree = Tree(CALLS, DOWN, asks=True)
    tree.ask()
    [request] = tree.child().thread().messages()[-1].message["tool_approval_requests"]
    record_approval(tree.child(), request["approval_id"], approved)

    assert tree.ask() == (MAY_HAVE_RUN if approved else NO_CALL)
    assert tree.pay.ran == (1 if approved else 0)


def test_the_application_finds_the_error_of_a_run_that_did_not_begin() -> None:
    tree = Tree(known=ModeRegistry({"default": "other", "modes": {"other": {"tools": []}}}))

    result = tree.run()

    failure = "HarnessError (mode_not_configured)"
    assert result.to_tool_result() == f"The [researcher] subagent did not run: {failure}."
    assert [type(event) for event in tree.events] == [RunFailed]
    [event] = tree.events
    assert isinstance(event, RunFailed)
    assert (event.run_id, event.session_key) == (result.run_id, tree.child().key())
    assert event.failure == failure
    # Nothing began, so no run is stored for it.
    assert tree.child().run() is None
