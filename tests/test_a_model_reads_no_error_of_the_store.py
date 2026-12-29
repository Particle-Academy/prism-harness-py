"""When a store fails under a subagent or under ``complete_task``, the model reads a
text of this package. The events name the class of the error, and the log of a task
source has the error itself.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_runtime import a_session

from prism_harness import (
    AgentRuntime,
    AgentTask,
    FileSessionStore,
    HarnessError,
    HarnessEvent,
    HarnessEvents,
    HarnessTool,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    RunFailed,
    Session,
    StoreTaskSource,
    SubagentRunner,
    TaskCompletionTool,
    TaskOutcome,
    ToolRegistry,
)

ERROR = "E:/apps/state/4711.json is held"
NOT_CERTAIN = (
    "The outcome could not be stored for certain. Check the task before you report it again."
)
MODES = ModeRegistry(
    {
        "default": "chat",
        "modes": {
            "chat": {
                "system_prompt": "You delegate.",
                "tools": ["researcher"],
                "max_steps": 8,
                "subagents": {"researcher": {"mode": "child", "max_steps": 4}},
            },
            "child": {"system_prompt": "You look.", "tools": ["look"], "max_steps": 4},
            "worker": {"system_prompt": "You work.", "tools": ["complete_task"], "max_steps": 4},
        },
    }
)


class Store(FileSessionStore):
    """Fails for the keys that hold ``failing``, once there is one."""

    failing = ""

    def get(self, key: str) -> dict[str, Any] | None:
        self._look(key)
        return super().get(key)

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self._look(key)
        super().put(key, payload, ttl_seconds)

    def _look(self, key: str) -> None:
        if self.failing and self.failing in key:
            raise OSError(ERROR)


class Look:
    name = "look"

    def __init__(self, then: Callable[[], None]) -> None:
        self._then = then

    def handle(self, args: dict[str, Any]) -> str:
        self._then()
        return "seen"


def opened(store: Store, mode: str) -> tuple[PrismHarness, Session]:
    harness = PrismHarness(
        drivers={"files": lambda: store}, stores={"ephemeral": "files", "durable": "files"}
    )
    session = harness.for_(Participant("User", 1)).session("support")
    session.using_mode(mode).using_provider("anthropic").using_model("m")
    return harness, session


def model(call: LlmToolCall, asked: list[LlmRequest]) -> Callable[[LlmRequest], LlmResponse]:
    """Its first reply is the call, and in a subagent one call of ``look``."""

    def client(request: LlmRequest) -> LlmResponse:
        asked.append(request)
        if len(asked) == 1:
            calls = [call]
        elif len(asked) == 2 and request.system_prompt == "You look.":
            calls = [LlmToolCall("c2", "look", {})]
        else:
            return LlmResponse(text="done", finish_reason="stop")
        return LlmResponse(text="", finish_reason="tool_calls", tool_calls=calls)

    return client


def read(request: LlmRequest) -> str:
    """The one result the model reads. The store's error stands nowhere else."""
    [text] = [
        str(entry["result"]) for row in request.messages for entry in row.get("tool_results") or []
    ]
    assert ERROR not in str(request.messages) or ERROR in text
    return text


def after_a_subagent(
    tmp_path: Path, fails: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, list[str]]:
    """What the parent's model reads of its subagent, and what the events tell."""
    store = Store(tmp_path)
    harness, session = opened(store, "chat")
    asked: list[LlmRequest] = []
    told: list[HarnessEvent] = []
    events = HarnessEvents()
    events.listen(told.append)
    client = model(LlmToolCall("c1", "researcher", {"task": "Look"}), asked)

    def fail() -> None:
        if fails != "never":
            store.failing = "::sub::"

    if fails == "before":
        fail()
    if fails == "after-a-call-and-when-read-again":
        read_run = Session.run

        def run(self: Session) -> dict[str, Any] | None:
            store._look(self.key())
            return read_run(self)

        monkeypatch.setattr(Session, "run", run)

    context = RunContext.root("root", RunBudget(8))
    child = AgentRuntime(
        client=client, modes=MODES, tools=ToolRegistry().register(Look(fail)), events=events
    )
    tool = SubagentRunner(harness, child).tool(
        MODES.resolve("chat").subagents["researcher"], session, context, "root"
    )
    parent = AgentRuntime(client=client, modes=MODES, tools=ToolRegistry().register(tool))
    parent.send(session, "go", context=context)
    return read(asked[-1]), [event.failure for event in told if isinstance(event, RunFailed)]


@pytest.mark.parametrize(
    ("fails", "text"),
    [
        ("before", "The [researcher] subagent did not run: OSError."),
        ("after-a-call", "The [researcher] subagent failed. Calls it made may have run."),
        (
            "after-a-call-and-when-read-again",
            "The [researcher] subagent failed. Calls it made may have run.",
        ),
    ],
)
def test_a_store_that_fails_under_a_subagent(
    fails: str, text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said, failures = after_a_subagent(tmp_path, fails, monkeypatch)
    assert said == text
    assert failures and set(failures) <= {"OSError", "OSError: the run failed."}


def test_control_a_subagent_whose_store_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert after_a_subagent(tmp_path, "never", monkeypatch) == ("done", [])


class Fails(StoreTaskSource):
    """A source that fails in one of its two steps."""

    step = ""
    now = 1_735_689_600.0

    def __init__(self, directory: Path) -> None:
        store = FileSessionStore(directory)
        super().__init__(store, "session:tasks", lease_seconds=60, clock=lambda: self.now)

    def find(self, task_id: str) -> Any:
        if self.step == "read":
            raise OSError(ERROR)
        return super().find(task_id)

    def release(self, task: AgentTask, worker: str, outcome: TaskOutcome) -> None:
        if self.step == "stored-and-then":
            super().release(task, worker, outcome)
        if self.step == "lost":
            self.now += 1000
            assert self.claim("worker-2") is not None
        elif self.step.startswith("stored"):
            raise OSError(ERROR)
        super().release(task, worker, outcome)


def after_complete_task(tmp_path: Path, step: str, task_id: str = "t-1") -> str:
    source = Fails(tmp_path)
    source.add("Do the thing", "t-1")
    assert source.claim("agent-1") is not None
    source.step = step
    asked: list[LlmRequest] = []
    tool: HarnessTool = TaskCompletionTool(source, "agent-1")
    runtime = AgentRuntime(
        client=model(
            LlmToolCall("c1", "complete_task", {"task_id": task_id, "outcome": "done"}), asked
        ),
        modes=MODES,
        tools=ToolRegistry().register(tool),
    )
    runtime.send(a_session("worker"), "go")
    return read(asked[-1])


@pytest.mark.parametrize(
    ("step", "text"),
    [
        ("read", "The task could not be read. No outcome was recorded."),
        ("stored", NOT_CERTAIN),
        ("stored-and-then", NOT_CERTAIN),
    ],
)
def test_a_task_source_that_fails(
    step: str, text: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert after_complete_task(tmp_path, step) == text
    assert ERROR in caplog.text


def test_a_task_that_another_worker_holds_now(tmp_path: Path) -> None:
    error = HarnessError.task_lease_not_held("t-1", "this agent is not holding it")
    assert after_complete_task(tmp_path, "lost") == f"The tool failed: {error}"


def test_control_an_error_about_the_task_keeps_its_text(tmp_path: Path) -> None:
    error = HarnessError.task_not_found("t-9")
    assert after_complete_task(tmp_path, "", "t-9") == f"The tool failed: {error}"
