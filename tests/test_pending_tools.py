"""Tools that outlast their turn.

Every row enters where a host enters: ``runtime.send`` / ``send_structured``,
``decide`` / ``record_approval``, and the completion calls
(``runtime.complete_tool`` / ``expire_pending_tools``). The provider is a
scripted fake client; no live HTTP. Mirrors READY section A of the PHP
reference (sandbox/g387/g391-6-READY.txt).
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import urllib.parse
import warnings
from collections.abc import Callable
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    CancelOutcome,
    FileSessionStore,
    HarnessError,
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
    Session,
    StoreTaskSource,
    TaskCompletionTool,
    TaskOutcome,
    TaskState,
    ToolRegistry,
    record_approval,
)
from prism_harness.events import (
    HeldToolsCancelled,
    RunAwaitingTool,
    RunCancelled,
    RunCancelRequested,
    RunFinished,
    RunStarted,
)
from prism_harness.pending_tools import (
    BAD_DEADLINE,
    BAD_HANDLE,
    EXPIRED_TEXT,
    NOT_HERE,
    CompleteOutcome,
    PendingTool,
    pending_tool,
)

DOC = "write_doc"


class Clock:
    def __init__(self, start: int | None = None) -> None:
        self.now = int(time.time()) if start is None else start

    def __call__(self) -> int:
        return self.now


class Writer:
    """A 15-minute document writer: its job starts once, with the
    capability, and finishes later through the host."""

    def __init__(
        self,
        deadline: object = 3600,
        handle: object = None,
        explode: bool = False,
        on_start: Callable[[str], None] | None = None,
    ) -> None:
        self.deadline = deadline
        self.handle_value = handle
        self.explode = explode
        self.on_start = on_start
        self.capabilities: list[str] = []
        self.calls = 0

    @property
    def name(self) -> str:
        return DOC

    def start(self, capability: str) -> None:
        self.capabilities.append(capability)
        if self.explode:
            raise RuntimeError(f"could not start job with {capability}")
        if self.on_start is not None:
            self.on_start(capability)

    def handle(self, args: dict[str, Any]) -> Any:
        self.calls += 1
        return pending_tool(self.start, self.deadline, self.handle_value)  # type: ignore[arg-type]


class Echo:
    @property
    def name(self) -> str:
        return "echo"

    def handle(self, args: dict[str, Any]) -> Any:
        return f"echoed:{args.get('value', '')}"


class Script:
    def __init__(self, *responses: LlmResponse) -> None:
        self.responses = list(responses)
        self.sent: list[LlmRequest] = []

    def __call__(self, request: LlmRequest) -> LlmResponse:
        self.sent.append(request)
        return self.responses[min(len(self.sent) - 1, len(self.responses) - 1)]


def calls(*pairs: tuple[str, str]) -> LlmResponse:
    return LlmResponse(
        text="",
        finish_reason="tool_calls",
        cost_usd=0.0,
        tool_calls=[LlmToolCall(call_id, name, {"value": call_id}) for call_id, name in pairs],
    )


def done(text: str = "finished") -> LlmResponse:
    return LlmResponse(text=text, finish_reason="stop", cost_usd=0.0)


MODES = ModeRegistry(
    {
        "default": "chat",
        "modes": {
            "chat": {"system_prompt": "", "tools": [DOC, "echo"], "max_steps": 6},
            "capped": {"system_prompt": "", "tools": [DOC, "echo"], "max_steps": 2},
            "tasks": {"system_prompt": "", "tools": [DOC, "echo", "complete_task"], "max_steps": 6},
            "guarded": {
                "system_prompt": "",
                "tools": [DOC, "echo"],
                "max_steps": 6,
                "requires_approval": ["echo"],
            },
        },
    }
)


class World:
    def __init__(self, mode: str = "chat") -> None:
        self.directory = tempfile.mkdtemp(prefix="prism-harness-pending-")
        self.memory = MemorySessionStore()
        harness = PrismHarness(
            drivers={
                "memory": lambda: self.memory,
                "files": lambda: FileSessionStore(self.directory),
            },
            # Both halves on the files driver, whose lock every process
            # sharing the directory sees: a cancel is supported (it is
            # refused ``unsupported`` over a process-local lock).
            stores={"ephemeral": "files", "durable": "files"},
        )
        self.harness = harness
        self.session = harness.for_(Participant("User", 1)).session("support")
        self.session.using_mode(mode).using_provider("anthropic").using_model("claude-a")
        self.events = HarnessEvents()
        self.seen: list[HarnessEvent] = []
        self.events.listen(self.seen.append)
        self.clock = Clock()

    def other_session(self) -> Session:
        session = self.harness.for_(Participant("User", 2)).session("support")
        session.using_mode("chat").using_provider("anthropic").using_model("claude-a")
        return session

    def runtime(self, client: Script, writer: Writer, *extra: Any) -> AgentRuntime:
        registry = ToolRegistry().register(writer).register(Echo())
        for tool in extra:
            registry.register(tool)
        return AgentRuntime(
            client=client,
            modes=MODES,
            tools=registry,
            events=self.events,
            pending_clock=self.clock,
        )

    def stored_record(self) -> dict[str, Any] | None:
        """The durable pending-tool record, read from the store itself."""
        return FileSessionStore(self.directory).get(f"{self.session.key()}:pending-tools")

    def resumes(self, held_run: str) -> list[RunStarted]:
        """The runs started after ``held_run`` went pending: a resume is
        exactly an empty-prompt send, with its usual run.started (no
        run.resumed, amendment 1)."""
        starts = self.of(RunStarted)
        ids = [event.run_id for event in starts]
        return starts[ids.index(held_run) + 1 :] if held_run in ids else []

    def of(self, kind: type[Any]) -> list[Any]:
        return [event for event in self.seen if isinstance(event, kind)]

    def results_for(self, call_id: str) -> list[str]:
        return [
            entry["result"]
            for row in self.session.thread().rows()
            if row.get("type") == "tool_result"
            for entry in row.get("tool_results", [])
            if entry.get("tool_call_id") == call_id
        ]


# -- the run that goes pending, and the one that resumes -------------------------


def test_a_fifteen_minute_writer_completes_exactly_once() -> None:
    world = World()
    writer = Writer(deadline=1800, handle="job:doc-1")
    client = Script(calls(("c1", DOC)), done("the doc is ready"))
    runtime = world.runtime(client, writer)

    response = runtime.send(world.session, "write the doc")

    assert response.finish_reason == "awaiting_tool"
    assert response.awaiting_tool == [
        {
            "tool_call_id": "c1",
            "tool_name": DOC,
            "deadline_at": world.clock.now + 1800,
            "handle": "job:doc-1",
        }
    ]
    assert writer.calls == 1 and len(writer.capabilities) == 1
    assert re.fullmatch(r"phc_[0-9a-f]{64}", writer.capabilities[0])
    run = world.session.run()
    assert run is not None and run["status"] == "awaiting_tool"
    assert run["id"] == response.run_id
    # The held step's result is not in the thread yet; no further model step.
    assert world.results_for("c1") == []
    assert len(client.sent) == 1
    awaiting = world.of(RunAwaitingTool)
    assert len(awaiting) == 1
    assert HarnessEvents.to_dict(awaiting[0])["type"] == "run.awaiting_tool"
    assert awaiting[0].tool_call_ids == ("c1",)
    assert awaiting[0].deadline_at == world.clock.now + 1800
    assert not [e for e in world.of(RunFinished) if e.run_id == response.run_id]
    assert runtime.pending_tools(world.session) == [
        {
            "tool_call_id": "c1",
            "tool_name": DOC,
            "deadline_at": world.clock.now + 1800,
            "handle": "job:doc-1",
            "status": "pending",
        }
    ]

    world.clock.now += 900
    outcome = runtime.complete_tool(world.session, writer.capabilities[0], "doc written")

    assert outcome is CompleteOutcome.OK
    assert outcome.value == "ok"
    assert world.results_for("c1") == ["doc written"]
    assert len(world.resumes(response.run_id)) == 1
    assert len(client.sent) == 2
    assert "doc written" in json.dumps(client.sent[1].messages)
    run = world.session.run()
    assert run is not None and run["status"] == "completed"
    assert writer.calls == 1 and len(writer.capabilities) == 1
    assert runtime.pending_tools(world.session) == []
    # The result row is attributed to the run that went pending.
    rows = world.session.thread().messages()
    answer = [
        m for m in rows if m.message.get("type") == "tool_result" and m.message.get("tool_results")
    ]
    assert answer[-1].run_id == response.run_id
    # Once settled, a repeat finds nothing to complete.
    assert runtime.complete_tool(world.session, writer.capabilities[0], "again") is (
        CompleteOutcome.UNKNOWN
    )
    assert world.results_for("c1") == ["doc written"]


def test_a_duplicate_completion_is_already_done() -> None:
    world = World()
    writer = Writer()
    client = Script(calls(("c1", DOC), ("c2", DOC)), done())
    runtime = world.runtime(client, writer)

    response = runtime.send(world.session, "two jobs")
    held_run = response.run_id
    assert [entry["tool_call_id"] for entry in response.awaiting_tool] == ["c1", "c2"]
    first, second = writer.capabilities

    assert runtime.complete_tool(world.session, first, "one") is CompleteOutcome.OK
    assert runtime.complete_tool(world.session, first, "one again") is CompleteOutcome.ALREADY_DONE
    # Nothing recorded and nothing resumed until every call is settled.
    assert world.results_for("c1") == []
    assert world.resumes(held_run) == []
    assert [view["status"] for view in runtime.pending_tools(world.session)] == ["done", "pending"]

    assert runtime.complete_tool(world.session, second, "two") is CompleteOutcome.OK
    assert world.results_for("c1") == ["one"]
    assert world.results_for("c2") == ["two"]
    assert len(world.resumes(held_run)) == 1


def test_a_forged_guessed_or_foreign_capability_is_unknown() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    runtime.send(world.session, "go")
    real = writer.capabilities[0]
    store_before = world.stored_record()

    forged = [
        "phc_" + "0" * 64,
        "phc_" + "a" * 64,
        real.upper(),
        real + "\n",
        " " + real,
        real[:-1],
        real + "0",
        real.replace("phc_", "PHC_"),
        real.replace("phc_", "phc-"),
        "phc_" + real[4:].replace("a", "ａ"),
        hashlib.sha256(real.encode()).hexdigest(),
        "",
        None,
        12,
        real.encode(),
    ]
    for capability in forged:
        assert runtime.complete_tool(world.session, capability, "x") is CompleteOutcome.UNKNOWN  # type: ignore[arg-type]

    # Another session's capability is unknown here, and the real one is unknown there.
    other = world.other_session()
    assert runtime.complete_tool(other, real, "x") is CompleteOutcome.UNKNOWN
    assert world.stored_record() == store_before
    assert world.results_for("c1") == []
    assert runtime.complete_tool(world.session, real, "ok") is CompleteOutcome.OK


def test_a_passed_deadline_records_the_error_and_the_turn_continues() -> None:
    world = World()
    writer = Writer(deadline=60)
    client = Script(calls(("c1", DOC)), done("carried on"))
    runtime = world.runtime(client, writer)
    held_run = runtime.send(world.session, "go").run_id

    world.clock.now += 60
    outcome = runtime.complete_tool(world.session, writer.capabilities[0], "too late")

    assert outcome is CompleteOutcome.EXPIRED
    assert world.results_for("c1") == [EXPIRED_TEXT]
    assert EXPIRED_TEXT == "Error: the tool did not complete before its deadline."
    assert len(world.resumes(held_run)) == 1
    assert len(client.sent) == 2
    assert "too late" not in json.dumps(client.sent[1].messages)


def test_expire_pending_tools_settles_and_resumes() -> None:
    world = World()
    writer = Writer(deadline=60)
    client = Script(calls(("c1", DOC), ("c2", DOC)), done("carried on"))
    runtime = world.runtime(client, writer)
    held_run = runtime.send(world.session, "go").run_id

    assert runtime.expire_pending_tools(world.session) == 0
    assert world.resumes(held_run) == []
    world.clock.now += 61
    assert runtime.expire_pending_tools(world.session) == 2

    assert world.results_for("c1") == [EXPIRED_TEXT]
    assert world.results_for("c2") == [EXPIRED_TEXT]
    assert len(world.resumes(held_run)) == 1
    assert runtime.complete_tool(world.session, writer.capabilities[0], "late") is (
        CompleteOutcome.UNKNOWN
    )


@pytest.mark.parametrize("deadline", [0, -1, 86401, 10**9, 1.5, True, "60", None])
def test_a_deadline_outside_one_second_to_a_day_is_refused(deadline: object) -> None:
    world = World()
    writer = Writer(deadline=deadline)
    client = Script(calls(("c1", DOC)), done("went on"))

    response = world.runtime(client, writer).send(world.session, "go")

    assert writer.capabilities == []
    assert world.results_for("c1") == [BAD_DEADLINE]
    assert BAD_DEADLINE == "Not run: a pending tool's deadline must be between 1 and 86400 seconds."
    assert response.finish_reason == "stop"
    assert world.session.pending_tools() == []


@pytest.mark.parametrize("deadline", [1, 86400])
def test_the_deadline_bounds_are_inclusive(deadline: int) -> None:
    world = World()
    writer = Writer(deadline=deadline)

    response = world.runtime(Script(calls(("c1", DOC)), done()), writer).send(world.session, "go")

    assert response.finish_reason == "awaiting_tool"
    assert response.awaiting_tool[0]["deadline_at"] == world.clock.now + deadline


@pytest.mark.parametrize("handle", ["", " job", "job\n", "jöb", "a" * 129, "job one", 7, ["job"]])
def test_a_malformed_handle_is_refused(handle: object) -> None:
    world = World()
    writer = Writer(handle=handle)

    world.runtime(Script(calls(("c1", DOC)), done()), writer).send(world.session, "go")

    assert writer.capabilities == []
    assert world.results_for("c1") == [BAD_HANDLE]
    assert BAD_HANDLE == "Not run: a pending tool's handle is malformed."


def test_a_start_that_dispatches_then_raises_reads_interrupted_and_is_never_echoed() -> None:
    """F4 (round 3): start may have dispatched the job before it raised, so
    the result is the interrupted text, never "Not run"."""
    world = World()
    writer = Writer(explode=True)  # records (dispatches), then raises
    client = Script(calls(("c1", DOC)), done("went on"))

    world.runtime(client, writer).send(world.session, "go")

    assert len(writer.capabilities) == 1
    assert world.results_for("c1") == ["Tool call was interrupted, it may have run"]
    outputs = json.dumps(client.sent[1].messages)
    assert "Tool call was interrupted, it may have run" in outputs
    assert "Not run" not in outputs
    assert writer.capabilities[0] not in json.dumps(world.session.thread().rows())
    assert world.session.pending_tools() == []


def test_a_job_that_finishes_before_its_turn_parks_must_complete_again() -> None:
    """A completion while the call is still starting finds no pending call
    (amendment 5: only pending, done or expired match), so it is unknown and
    the job sends it again once the turn has parked."""
    world = World()
    holder: dict[str, Any] = {}

    def finish_now(capability: str) -> None:
        holder["early"] = holder["runtime"].complete_tool(world.session, capability, "instant")

    writer = Writer(on_start=finish_now)
    client = Script(calls(("c1", DOC)), done("all done"))
    holder["runtime"] = world.runtime(client, writer)

    response = holder["runtime"].send(world.session, "go")

    assert holder["early"] is CompleteOutcome.UNKNOWN
    assert response.finish_reason == "awaiting_tool"
    assert holder["runtime"].complete_tool(world.session, writer.capabilities[0], "instant") is (
        CompleteOutcome.OK
    )
    assert world.results_for("c1") == ["instant"]
    assert client.sent[-1] is not client.sent[0]


# -- while pending ----------------------------------------------------------------


def test_a_new_message_or_decision_while_pending_is_refused_before_any_run_row() -> None:
    world = World()
    writer = Writer()
    client = Script(calls(("c1", DOC)), done())
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "go")
    starts = len(world.of(RunStarted))

    for attempt in (
        lambda: runtime.send(world.session, "are you there?"),
        lambda: runtime.send(world.session, ""),
        lambda: runtime.send_structured(world.session, "doc?", {"type": "object"}),
        lambda: runtime.decide(world.session, "apr_x", True),
        lambda: record_approval(world.session, "apr_x", True),
    ):
        with pytest.raises(HarnessError) as raised:
            attempt()
        assert raised.value.code == "awaiting_tool"
        assert "awaiting_tool" in str(raised.value)

    assert len(world.of(RunStarted)) == starts
    run = world.session.run()
    assert run is not None and run["id"] == held.run_id and run["status"] == "awaiting_tool"
    assert len(client.sent) == 1


def test_once_every_deadline_passed_a_new_message_settles_them_and_proceeds() -> None:
    world = World()
    writer = Writer(deadline=30)
    client = Script(calls(("c1", DOC)), done("fresh"))
    runtime = world.runtime(client, writer)
    runtime.send(world.session, "go")

    world.clock.now += 31
    response = runtime.send(world.session, "new question")

    assert response.text == "fresh"
    assert world.results_for("c1") == [EXPIRED_TEXT]
    assert world.session.pending_tools() == []


def test_an_approved_call_resolved_on_resume_may_not_go_pending() -> None:
    world = World("guarded")
    writer = Writer()
    modes = ModeRegistry(
        {
            "modes": {
                "guarded": {
                    "system_prompt": "",
                    "tools": [DOC],
                    "max_steps": 6,
                    "requires_approval": [DOC],
                }
            }
        }
    )
    client = Script(calls(("c1", DOC)), done("after"))
    runtime = AgentRuntime(
        client=client,
        modes=modes,
        tools=ToolRegistry().register(writer),
        events=world.events,
        pending_clock=world.clock,
    )
    parked = runtime.send(world.session, "go")
    record_approval(world.session, parked.pending_approvals[0].id, True)

    runtime.send(world.session, "")

    assert writer.calls == 1
    assert writer.capabilities == []
    assert world.results_for("c1") == [NOT_HERE]
    assert NOT_HERE == "Not run: this tool can go pending only inside a harness model step."


def test_a_held_step_that_also_asks_a_person_does_not_resume() -> None:
    world = World("guarded")
    writer = Writer()
    client = Script(calls(("c1", DOC), ("c2", "echo")), done("approved and done"))
    runtime = world.runtime(client, writer)

    response = runtime.send(world.session, "go")
    assert response.finish_reason == "awaiting_tool"
    assert [approval.tool for approval in response.pending_approvals] == ["echo"]

    assert runtime.complete_tool(world.session, writer.capabilities[0], "doc") is CompleteOutcome.OK

    assert world.results_for("c1") == ["doc"]
    assert world.resumes(response.run_id) == []
    assert len(client.sent) == 1
    # The session now waits on the person, as usual.
    runtime.decide(world.session, response.pending_approvals[0].id, True)
    final = runtime.send(world.session, "")
    assert final.text == "approved and done"
    assert world.results_for("c2") == ["echoed:c2"]


def test_the_other_calls_of_the_held_step_run_once_and_are_recorded_with_it() -> None:
    world = World()
    writer = Writer()
    client = Script(calls(("c1", "echo"), ("c2", DOC), ("c3", "echo")), done())
    runtime = world.runtime(client, writer)

    runtime.send(world.session, "go")
    assert world.results_for("c1") == []
    runtime.complete_tool(world.session, writer.capabilities[0], "doc")

    rows = [row for row in world.session.thread().rows() if row.get("tool_results")]
    assert [[entry["tool_call_id"] for entry in row["tool_results"]] for row in rows] == [
        ["c1", "c2", "c3"]
    ]
    assert world.results_for("c1") == ["echoed:c1"]


# -- held tasks -----------------------------------------------------------------


def test_a_held_task_is_never_reclaimed_and_returns_to_its_worker() -> None:
    world = World("tasks")
    tasks = world.session.tasks(lease_seconds=60)
    tasks.add("write the doc", "t-1")
    tasks.add("something else", "t-2")
    claimed = tasks.claim("worker-a")
    assert claimed is not None and claimed.id == "t-1"
    writer = Writer(deadline=7200)
    runtime = world.runtime(
        Script(calls(("c1", DOC)), done()), writer, TaskCompletionTool(tasks, "worker-a")
    )
    response = runtime.send(world.session, "go")

    held = tasks.find("t-1")
    assert held is not None and held.state is TaskState.HELD
    assert held.state.value == "held"
    assert held.held_run == response.run_id
    assert held.held_call == "c1"
    assert held.held_until == world.clock.now + 7200
    assert held.claimed_by == "worker-a"
    # Claim skips it; release and extension are refused.
    second = tasks.claim("worker-b")
    assert second is not None and second.id == "t-2"
    assert tasks.claim("worker-c") is None
    with pytest.raises(HarnessError) as refused:
        tasks.release(held, "worker-a", TaskOutcome.DONE)
    assert refused.value.code == "task_lease_not_held"

    runtime.complete_tool(world.session, writer.capabilities[0], "doc")

    back = tasks.find("t-1")
    assert back is not None and back.state is TaskState.CLAIMED
    assert back.claimed_by == "worker-a"
    assert back.held_run is None
    tasks.release(back, "worker-a", TaskOutcome.DONE)


def test_lease_expiry_ignores_a_held_task_until_its_hold_ends() -> None:
    store = FileSessionStore(tempfile.mkdtemp(prefix="prism-harness-held-"))
    now = {"t": 1_000_000.0}
    tasks = StoreTaskSource(store, "s:tasks", lease_seconds=60, clock=lambda: now["t"])
    tasks.add("job", "t-1")
    tasks.claim("worker-a")
    assert tasks.hold_claimed("run-1", "c1", 1_005_000, ["worker-a"]) == ["t-1"]

    now["t"] = 1_000_061  # the claim's lease has lapsed: a held task ignores it
    task = tasks.find("t-1")
    assert task is not None and task.state is TaskState.HELD
    assert tasks.pending() == 0
    assert tasks.claim("worker-b") is None

    # Past held_until it reads as claimed by the same worker, for one lease.
    now["t"] = 1_005_000
    task = tasks.find("t-1")
    assert task is not None and task.state is TaskState.CLAIMED
    assert task.claimed_by == "worker-a"
    assert task.claimed_until == 1_005_060
    now["t"] = 1_005_060
    assert tasks.claim("worker-b") is not None
    stored = store.get("s:tasks")
    assert stored is not None
    assert all("held_run" not in record for record in stored["tasks"])


def test_a_held_task_records_its_fields_and_drops_them_when_released() -> None:
    store = FileSessionStore(tempfile.mkdtemp(prefix="prism-harness-held-"))
    tasks = StoreTaskSource(store, "s:tasks", lease_seconds=60, clock=lambda: 100.0)
    tasks.add("job", "t-1")
    tasks.claim("worker-a")
    tasks.hold_claimed("run-1", "c1", 5000, ["worker-a"])

    stored = store.get("s:tasks")
    assert stored is not None
    record = stored["tasks"][0]
    assert record["state"] == "held"
    assert (record["held_run"], record["held_call"], record["held_until"]) == ("run-1", "c1", 5000)
    assert tasks.release_held("run-1") == ["t-1"]
    stored = store.get("s:tasks")
    assert stored is not None
    assert stored["tasks"][0] == {
        "claimed_by": "worker-a",
        "claimed_until": 160,
        "id": "t-1",
        "instruction": "job",
        "state": "claimed",
    }


# -- the capability never leaks ---------------------------------------------------


def _encodings(capability: str) -> list[str]:
    body = capability[4:]
    raw = bytes.fromhex(body)
    return [
        capability,
        body,
        capability.encode().hex(),
        base64.b64encode(capability.encode()).decode(),
        base64.urlsafe_b64encode(capability.encode()).decode().rstrip("="),
        base64.b64encode(raw).decode(),
        base64.urlsafe_b64encode(raw).decode().rstrip("="),
        raw.hex(),
        urllib.parse.quote(capability, safe=""),
    ]


def _everything_stored(world: World) -> str:
    parts: list[str] = []
    for root, _dirs, files in os.walk(world.directory):
        for name in files:
            with open(os.path.join(root, name), "rb") as handle:
                parts.append(handle.read().decode("utf-8", errors="replace"))
    parts.append(json.dumps(world.memory.__dict__, default=repr))
    return "\n".join(parts)


def test_the_capability_never_leaks_through_events_logs_store_or_thread() -> None:
    world = World()
    lines: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())
            lines.append(repr(record.args))

    capture = Capture(level=logging.DEBUG)
    root = logging.getLogger()
    previous = root.level
    root.addHandler(capture)
    root.setLevel(logging.DEBUG)
    writer = Writer(deadline=1800)
    snapshots: list[str] = []
    client = Script(calls(("c1", DOC), ("c2", DOC)), done("resumed"))
    runtime = world.runtime(client, writer)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            held = runtime.send(world.session, "go")
            record = world.stored_record()
            assert record is not None
            stored_hashes = sorted(str(call["hash"]) for call in record["calls"])
            snapshots.append(_everything_stored(world))
            snapshots.append(repr(held))
            snapshots.append(json.dumps(runtime.pending_tools(world.session)))
            world.clock.now += 900
            for capability in writer.capabilities:
                snapshots.append(_everything_stored(world))
                runtime.complete_tool(world.session, capability, "ok")
            snapshots.append(_everything_stored(world))
            # A refused call says nothing about any capability either.
            try:
                runtime.complete_tool(world.session, writer.capabilities[0], "again")
            except HarnessError as error:  # pragma: no cover - never raised
                snapshots.append(str(error))
    finally:
        root.removeHandler(capture)
        root.setLevel(previous)

    assert len(writer.capabilities) == 2
    assert len(world.resumes(held.run_id)) == 1
    haystack = "\n".join(
        [
            *snapshots,
            *lines,
            *(str(warning.message) for warning in caught),
            *(json.dumps(HarnessEvents.to_dict(event), default=repr) for event in world.seen),
            *(repr(event) for event in world.seen),
            json.dumps(world.session.thread().rows()),
            json.dumps([request.messages for request in client.sent]),
        ]
    )
    for capability in writer.capabilities:
        for form in _encodings(capability):
            assert form not in haystack, f"capability leaked as {form[:12]}..."
    # The store held only the hash while the calls were pending.
    hashes = [hashlib.sha256(capability.encode()).hexdigest() for capability in writer.capabilities]
    assert stored_hashes == sorted(hashes)
    assert all(digest in snapshots[0] for digest in hashes)


def test_pending_tools_never_shows_a_hash() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    runtime.send(world.session, "go")

    view = world.session.pending_tools()

    assert set(view[0]) == {"tool_call_id", "tool_name", "deadline_at", "handle", "status"}
    digest = hashlib.sha256(writer.capabilities[0].encode()).hexdigest()
    assert digest not in json.dumps(view)


def test_pending_tool_is_a_value() -> None:
    value = pending_tool(lambda _capability: None)
    assert isinstance(value, PendingTool)
    assert value.deadline_seconds == 3600
    assert value.handle is None


def test_a_resume_that_fails_is_reported_by_class_and_the_completion_still_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    world = World()
    writer = Writer()
    first = calls(("c1", DOC))

    class Failing(Script):
        def __call__(self, request: LlmRequest) -> LlmResponse:
            self.sent.append(request)
            if len(self.sent) > 1:
                raise RuntimeError("provider said secret-detail")
            return first

    client = Failing()
    runtime = world.runtime(client, writer)
    runtime.send(world.session, "go")

    with caplog.at_level(logging.WARNING):
        outcome = runtime.complete_tool(world.session, writer.capabilities[0], "the doc")

    assert outcome is CompleteOutcome.OK
    assert world.results_for("c1") == ["the doc"]
    assert len(client.sent) == 2
    assert "RuntimeError" in caplog.text
    assert "secret-detail" not in caplog.text


# -- independent review of tools that outlast their turn (F1, F2, F3, F8, F11) ---------------------------


def test_f1_a_resume_keeps_the_narrowed_offer_and_spends_against_the_original_cap() -> None:
    """F1: the resumed turn is offered only what the run that went pending
    was offered, and its steps count against the same cap (max_steps 2):
    two steps in all, however many resumes."""
    world = World("capped")
    writer = Writer()
    client = Script(calls(("c1", DOC)), calls(("c2", DOC)), done("never reached"))
    runtime = world.runtime(client, writer)

    held = runtime.send(world.session, "go", tool_names=[DOC])
    assert [tool.name for tool in client.sent[0].tools] == [DOC]
    runtime.complete_tool(world.session, writer.capabilities[0], "one")

    assert len(client.sent) == 2
    assert [tool.name for tool in client.sent[1].tools] == [DOC]
    assert len(world.resumes(held.run_id)) == 1
    runtime.complete_tool(world.session, writer.capabilities[1], "two")

    # The cap was two steps: the second resume takes none.
    assert len(client.sent) == 2
    assert world.results_for("c2") == ["two"]


def test_f1_a_turn_under_a_host_context_is_settled_and_never_auto_resumed() -> None:
    """F1: a host's context (its ledger, cap, fallback narrowing) cannot be
    persisted faithfully, so its turn is settled and the resume left to the
    host, which sends again with its own context."""
    world = World()
    writer = Writer()
    client = Script(calls(("c1", DOC)), done("after"))
    runtime = world.runtime(client, writer)
    context = RunContext.root("host-run", RunBudget(4, max_cost_usd=1.0))

    held = runtime.send(world.session, "go", context=context)
    assert held.finish_reason == "awaiting_tool"
    assert runtime.complete_tool(world.session, writer.capabilities[0], "doc") is (
        CompleteOutcome.OK
    )

    assert len(client.sent) == 1
    assert world.resumes(held.run_id) == []
    assert world.results_for("c1") == ["doc"]
    resumed = runtime.send(world.session, "", context=context)
    assert resumed.text == "after"
    assert context.ledger.steps == 2


class Abort(BaseException):
    """Host code stopping the process from inside start."""


def test_f2_the_capability_never_reaches_an_exception_a_traceback_or_a_repr() -> None:
    world = World()

    class Vault:
        """Keeps the capability out of this test's own frame locals' repr."""

        value = ""

        def __repr__(self) -> str:
            return "Vault()"

    vault = Vault()

    def start(capability: str) -> None:
        vault.value = capability
        raise Abort(f"stopping with {capability}")

    class Stopper:
        name = DOC

        def handle(self, args: dict[str, Any]) -> Any:
            return pending_tool(start, 60)

    runtime = AgentRuntime(
        client=Script(calls(("c1", DOC)), done()),
        modes=MODES,
        tools=ToolRegistry().register(Stopper()).register(Echo()),
        events=world.events,
        pending_clock=world.clock,
    )
    with pytest.raises(Abort) as raised:
        runtime.send(world.session, "go")

    import traceback

    formatted = "".join(
        traceback.TracebackException.from_exception(raised.value, capture_locals=True).format()
    )
    assert vault.value.startswith("phc_")
    for form in _encodings(vault.value):
        assert form not in formatted
        assert form not in repr(raised.value)
        assert form not in str(raised.value)
    assert world.session.pending_tools() == []


def test_f3_cancelling_a_run_awaiting_tools_settles_every_call_and_never_resumes() -> None:
    world = World("tasks")
    tasks = world.session.tasks(lease_seconds=60)
    tasks.add("write the doc", "t-1")
    tasks.claim("worker-a")
    writer = Writer()
    client = Script(calls(("c1", DOC), ("c2", DOC)), done("never"))
    runtime = world.runtime(client, writer, TaskCompletionTool(tasks, "worker-a"))
    held = runtime.send(world.session, "go")
    task = tasks.find("t-1")
    assert task is not None and task.state is TaskState.HELD

    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK

    # R2 as amended: every held call started, so it may have run.
    assert world.results_for("c1") == ["Tool call was interrupted, it may have run"]
    assert world.results_for("c2") == ["Tool call was interrupted, it may have run"]
    assert "Not run" not in json.dumps(world.session.thread().rows())
    assert len(client.sent) == 1
    assert world.resumes(held.run_id) == []
    assert world.session.pending_tools() == []
    # R2: only the hashes stay, so a late completion reads already_done.
    kept = world.stored_record()
    assert kept is not None
    assert kept["held"] == [] and kept["cancelled"] is True
    assert kept["run_id"] == held.run_id
    hashes = sorted(hashlib.sha256(c.encode()).hexdigest() for c in writer.capabilities)
    assert sorted(call["hash"] for call in kept["calls"]) == hashes
    assert all(set(call) == {"id", "hash", "status"} for call in kept["calls"])
    assert {call["status"] for call in kept["calls"]} == {"cancelled"}
    run = world.session.run()
    assert run is not None and run["status"] == "cancelled"
    back = tasks.find("t-1")
    assert back is not None and back.state is TaskState.CLAIMED
    for capability in writer.capabilities:
        assert runtime.complete_tool(world.session, capability, "late") is (
            CompleteOutcome.ALREADY_DONE
        )
    assert "late" not in json.dumps(world.session.thread().rows())
    # Not twice, and never another run.
    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.NOT_RUNNING
    assert runtime.cancel(world.session, "some-other-run") is CancelOutcome.REFUSED


def test_f8_the_conversation_is_not_cleared_while_a_call_is_pending() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    runtime.send(world.session, "go")
    rows = world.session.thread().rows()

    with pytest.raises(HarnessError) as refused:
        world.session.thread().clear()

    assert refused.value.code == "awaiting_tool"
    assert world.session.thread().rows() == rows
    runtime.complete_tool(world.session, writer.capabilities[0], "doc")
    world.session.thread().clear()
    assert world.session.thread().rows() == []


def test_f11_only_claims_this_run_can_answer_for_are_held_until_the_latest_deadline() -> None:
    world = World("tasks")
    tasks = world.session.tasks(lease_seconds=60)
    tasks.add("ours", "t-1")
    tasks.add("someone else's", "t-2")
    assert tasks.claim("worker-a") is not None
    assert tasks.claim("worker-x") is not None
    writer = Writer(deadline=60)

    deadlines = iter([60, 7200])

    class Two:
        name = DOC

        def handle(self, args: dict[str, Any]) -> Any:
            return pending_tool(writer.start, next(deadlines))

    runtime = AgentRuntime(
        client=Script(calls(("c1", DOC), ("c2", DOC)), done()),
        modes=MODES,
        tools=ToolRegistry()
        .register(Two())
        .register(Echo())
        .register(TaskCompletionTool(tasks, "worker-a")),
        events=world.events,
        pending_clock=world.clock,
    )
    runtime.send(world.session, "go")

    ours, theirs = tasks.find("t-1"), tasks.find("t-2")
    assert ours is not None and ours.state is TaskState.HELD
    assert ours.held_until == world.clock.now + 7200
    assert theirs is not None and theirs.state is TaskState.CLAIMED
    assert theirs.claimed_by == "worker-x"


def test_f11_a_run_with_no_task_identity_holds_no_claim() -> None:
    world = World()
    tasks = world.session.tasks(lease_seconds=60)
    tasks.add("a host's job", "t-1")
    tasks.claim("worker-a")
    writer = Writer()
    world.runtime(Script(calls(("c1", DOC)), done()), writer).send(world.session, "go")

    task = tasks.find("t-1")
    assert task is not None and task.state is TaskState.CLAIMED


@pytest.mark.parametrize(
    "facts",
    [
        None,
        "everything",
        {"agent": None, "steps_left": -1, "cost_left": None},
        {"agent": None, "steps_left": True, "cost_left": None},
        {"agent": None, "steps_left": 0, "cost_left": None},
        {"agent": None, "steps_left": 3, "cost_left": 0.0},
        {"agent": 7, "steps_left": 3, "cost_left": None},
        {"agent": "someone-else", "steps_left": 3, "cost_left": None},
        # The run actor is not the agent: a record naming none is refused.
        {"actor": None, "steps_left": 3, "cost_left": None},
        {"agent": None, "actor": None, "steps_left": 3, "cost_left": None, "extra": 1},
        {"steps_left": 3},
    ],
)
def test_resume_facts_that_are_not_the_harness_shape_never_resume(facts: object) -> None:
    """A stored record edited by hand (or by anything but this harness) is
    settled, never resumed on facts it cannot trust (F1 fails closed)."""
    world = World()
    writer = Writer()
    client = Script(calls(("c1", DOC)), done("resumed"))
    runtime = world.runtime(client, writer)
    held = runtime.send(world.session, "go")
    record = world.session.pending_tool_record()
    assert record is not None
    record["resume"] = facts
    world.session.put_pending_tool_record(record)

    assert runtime.complete_tool(world.session, writer.capabilities[0], "doc") is (
        CompleteOutcome.OK
    )

    assert world.results_for("c1") == ["doc"]
    assert len(client.sent) == 1
    assert world.resumes(held.run_id) == []


def test_f2_a_system_exit_from_start_keeps_its_exit_code() -> None:
    world = World()

    def start(capability: str) -> None:
        raise SystemExit(3)

    class Exits:
        name = DOC

        def handle(self, args: dict[str, Any]) -> Any:
            return pending_tool(start, 60)

    runtime = AgentRuntime(
        client=Script(calls(("c1", DOC)), done()),
        modes=MODES,
        tools=ToolRegistry().register(Exits()).register(Echo()),
        pending_clock=world.clock,
    )
    with pytest.raises(SystemExit) as raised:
        runtime.send(world.session, "go")

    assert raised.value.code == 3


def test_r1_the_resume_record_is_the_harness_shape() -> None:
    world = World("capped")
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    runtime.send(world.session, "go", tool_names=[DOC])

    record = world.stored_record()
    assert record is not None
    assert record["tool_names"] == [DOC]
    assert {"agent", "actor", "steps_left", "cost_left"} <= set(record["resume"])
    assert record["resume"]["agent"] is None
    assert record["resume"]["actor"] is None
    assert record["resume"]["steps_left"] == 1
    assert record["resume"]["cost_left"] is None


def test_r1_a_stored_offer_only_narrows() -> None:
    """A record whose tool_names were widened by hand offers nothing the
    mode and this turn would not."""
    world = World("capped")
    writer = Writer()
    client = Script(calls(("c1", DOC)), done("after"))
    runtime = world.runtime(client, writer)
    runtime.send(world.session, "go", tool_names=[DOC])
    record = world.session.pending_tool_record()
    assert record is not None
    record["tool_names"] = [DOC, "echo", "shell", "*"]
    world.session.put_pending_tool_record(record)
    runtime.complete_tool(world.session, writer.capabilities[0], "doc")

    assert len(client.sent) == 2
    assert {tool.name for tool in client.sent[1].tools} <= {DOC, "echo"}
    assert "shell" not in {tool.name for tool in client.sent[1].tools}


# -- fresh PHP review (structured seam, failed after hold, cost_left) -------------


SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def _paired_call(call_id: str) -> LlmResponse:
    return LlmResponse(
        text="",
        finish_reason="tool_calls",
        cost_usd=0.0,
        tool_calls=[LlmToolCall(call_id, DOC, {}, result_id=f"fc_{call_id}")],
    )


@pytest.mark.parametrize("mode", ["chat", "capped"])
def test_a_structured_turn_holds_its_step_and_never_sends_the_marker(mode: str) -> None:
    from prism_harness.pending_tools import MARKER

    world = World(mode)
    writer = Writer()
    client = Script(_paired_call("c1"), done("resumed"))
    runtime = world.runtime(client, writer)

    held = runtime.send_structured(world.session, "go", SCHEMA)

    assert held.finish_reason == "awaiting_tool"
    assert [entry["tool_call_id"] for entry in held.awaiting_tool] == ["c1"]
    assert held.structured is None
    with pytest.raises(HarnessError) as refused:
        runtime.send_structured(world.session, "again", SCHEMA)
    assert refused.value.code == "awaiting_tool"
    assert MARKER not in json.dumps(world.session.thread().rows())

    assert runtime.complete_tool(world.session, writer.capabilities[0], "the doc") is (
        CompleteOutcome.OK
    )

    assert len(client.sent) == 2
    for request in client.sent:
        assert MARKER not in json.dumps(request.messages)
    outputs = [
        entry
        for message in client.sent[1].messages
        if message.get("type") == "tool_result"
        for entry in message.get("tool_results", [])
        if entry.get("tool_call_id") == "c1"
    ]
    assert [(entry["tool_call_result_id"], entry["result"]) for entry in outputs] == [
        ("fc_c1", "the doc")
    ]
    assert MARKER not in json.dumps(world.session.thread().rows())


def test_a_run_that_fails_after_its_step_was_held_can_be_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listener cannot fail a run here (events are delivered guarded), so
    the failure after the hold is a store write: the task hold that follows
    the held record."""
    world = World()

    def broken(*_args: object, **_kwargs: object) -> list[str]:
        raise RuntimeError("the task store is down")

    monkeypatch.setattr(StoreTaskSource, "hold_claimed", broken)
    writer = Writer()
    client = Script(calls(("c1", DOC)), done("never"))
    runtime = world.runtime(client, writer)

    with pytest.raises(RuntimeError):
        runtime.send(world.session, "go")
    run = world.session.run()
    assert run is not None and run["status"] == "failed"
    held_run = str(run["id"])
    with pytest.raises(HarnessError) as refused:
        runtime.send(world.session, "next")
    assert refused.value.code == "awaiting_tool"

    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK

    assert world.results_for("c1") == ["Tool call was interrupted, it may have run"]
    assert runtime.complete_tool(world.session, writer.capabilities[0], "late") is (
        CompleteOutcome.ALREADY_DONE
    )
    # The F3 ruling: the HELD TOOLS are cancelled, not the run.
    after = world.session.run()
    assert after is not None and after["status"] == "failed"
    assert after["held_cancelled"] is True
    assert _cancel_sequence(world) == ["requested:ended_holding", "held-cancelled:c1"]
    assert runtime.cancel(world.session, held_run) is CancelOutcome.NOT_RUNNING
    assert len(client.sent) == 1
    assert world.resumes(held_run) == []
    assert world.session.pending_tools() == []


@pytest.mark.parametrize(("cost_left", "calls_after"), [(1e9, 3), (0.5, 2), (None, 3)])
def test_a_stored_cost_left_only_narrows_what_the_resume_may_spend(
    cost_left: float | None, calls_after: int
) -> None:
    """cost_left is the min with the configured cap. A turn the runtime
    resumes on its own has no host context, so its configured cost cap is
    none: a forged 1e9 changes nothing (the same calls as no cap), and a
    smaller one stops the resume once crossed (the call that crosses it is
    paid for)."""
    world = World()
    writer = Writer()
    step = LlmResponse(
        text="", finish_reason="tool_calls", cost_usd=0.4, tool_calls=[LlmToolCall("e", "echo", {})]
    )
    client = Script(calls(("c1", DOC)), step, step, done("end"))
    runtime = world.runtime(client, writer)
    runtime.send(world.session, "go")
    record = world.session.pending_tool_record()
    assert record is not None and isinstance(record.get("resume"), dict)
    record["resume"]["cost_left"] = cost_left
    world.session.put_pending_tool_record(record)

    runtime.complete_tool(world.session, writer.capabilities[0], "doc")

    assert len(client.sent) - 1 == calls_after


def test_a_call_after_an_in_step_cancel_never_starts_its_job() -> None:
    """F1 (round 3): one step, a stopper that cancels the run, then
    write_report. The pending open re-checks the run's cancel flag: start is
    never called, no record is kept, and the call reads "Not run: the run was
    cancelled."."""
    from prism_harness.runtime import current_turn_run

    world = World()

    class Stopper:
        name = "echo"

        def handle(self, args: dict[str, Any]) -> Any:
            run = current_turn_run(world.session.key())
            assert run is not None
            run.ledger.cancel()
            return "stopped"

    writer = Writer()
    client = Script(calls(("s1", "echo"), ("c1", DOC)), done("never"))
    runtime = AgentRuntime(
        client=client,
        modes=MODES,
        tools=ToolRegistry().register(writer).register(Stopper()),
        events=world.events,
        pending_clock=world.clock,
    )

    response = runtime.send(world.session, "go")

    assert writer.capabilities == []
    assert response.finish_reason != "awaiting_tool"
    assert world.results_for("s1") == ["stopped"]
    assert world.results_for("c1") == ["Not run: the run was cancelled."]
    assert world.stored_record() is None
    assert world.session.pending_tools() == []
    assert len(client.sent) == 1


def test_a_cancel_from_inside_the_pending_tools_own_handler_starts_nothing() -> None:
    from prism_harness.runtime import current_turn_run

    world = World()
    started: list[str] = []

    class CancelsThenPends:
        name = DOC

        def handle(self, args: dict[str, Any]) -> Any:
            run = current_turn_run(world.session.key())
            assert run is not None
            run.ledger.cancel()
            return pending_tool(started.append, 60)

    client = Script(calls(("c1", DOC)), done("never"))
    runtime = AgentRuntime(
        client=client,
        modes=MODES,
        tools=ToolRegistry().register(CancelsThenPends()).register(Echo()),
        events=world.events,
        pending_clock=world.clock,
    )

    runtime.send(world.session, "go")

    assert started == []
    assert world.results_for("c1") == ["Not run: the run was cancelled."]
    assert world.stored_record() is None
    assert world.of(RunAwaitingTool) == []


def _cancel_pair(world: World) -> list[tuple[str, object]]:
    return [
        (HarnessEvents.to_dict(event)["type"], HarnessEvents.to_dict(event).get("state"))
        for event in world.seen
        if isinstance(event, (RunCancelRequested, RunCancelled))
    ]


def test_cancelling_a_run_awaiting_its_tools_emits_the_pair() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    held = runtime.send(world.session, "go")

    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK

    assert _cancel_pair(world) == [
        ("run.cancel_requested", "awaiting_tool"),
        ("run.cancelled", None),
    ]


def test_a_run_that_completed_while_its_step_was_held_keeps_completed() -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC), ("c2", DOC)), done()), writer)
    held = runtime.send(world.session, "go")
    world.session.complete_run(held.run_id, "stop")  # simulated: it ended while held

    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.OK

    assert _cancel_sequence(world) == ["requested:ended_holding", "held-cancelled:c1,c2"]
    run = world.session.run()
    assert run is not None and run["status"] == "completed"
    assert run["held_cancelled"] is True
    assert world.results_for("c1") == ["Tool call was interrupted, it may have run"]
    assert world.session.pending_tools() == []
    assert runtime.cancel(world.session, held.run_id) is CancelOutcome.NOT_RUNNING
    for capability in writer.capabilities:
        assert runtime.complete_tool(world.session, capability, "late") is (
            CompleteOutcome.ALREADY_DONE
        )
    assert _cancel_sequence(world) == ["requested:ended_holding", "held-cancelled:c1,c2"]


def _cancel_sequence(world: World) -> list[str]:
    out: list[str] = []
    for event in world.seen:
        data = HarnessEvents.to_dict(event)
        if isinstance(event, RunCancelRequested):
            out.append(f"requested:{data['state']}")
        elif isinstance(event, HeldToolsCancelled):
            out.append("held-cancelled:" + ",".join(data["tool_call_ids"]))
        elif isinstance(event, RunCancelled):
            out.append("cancelled")
    return out


@pytest.mark.parametrize(
    ("status", "outcome", "pair"),
    [
        ("reaped", "not-running", []),
        ("cancelled", "not-running", []),
        # A run stored ``running`` is cancelled as a running run (the one
        # durable cancel): its flag is set and it stops at its next check.
        # Its held tools are not cancelled as ``ended_holding``.
        ("running", "ok", [("run.cancel_requested", "running")]),
    ],
)
def test_only_named_ended_statuses_are_cancelled_as_ended_holding(
    status: str, outcome: str, pair: list[tuple[str, object]]
) -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    held = runtime.send(world.session, "go")
    world.session._finish_run(held.run_id, status, {})

    assert runtime.cancel(world.session, held.run_id).value == outcome

    assert _cancel_pair(world) == pair
    assert not any(isinstance(event, HeldToolsCancelled) for event in world.seen)
    assert [view["status"] for view in world.session.pending_tools()] == ["pending"]


# -- r4: races on the ended_holding path --------------------------------------------


def _held_cancel_runs(world: World) -> dict[str, Any]:
    """The held-cancel marks, read straight from the store: the session's
    index (``<session>:held-cancel``, the last 20 runs) and each run's own
    key (``<session>:held-cancel:<run_id>``); a run counts only when both
    hold it. Every run's key outside the index is asserted gone."""
    store = FileSessionStore(world.directory)
    key = world.session.key()
    index = store.get(f"{key}:held-cancel")
    listed = index.get("runs") if isinstance(index, dict) else None
    marks: dict[str, Any] = {}
    for run_id in listed if isinstance(listed, list) else []:
        mark = store.get(f"{key}:held-cancel:{run_id}")
        if isinstance(mark, dict) and mark.get("run_id") == run_id and mark.get("held_cancelled"):
            marks[run_id] = True
    return marks


def _ended_holding(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> tuple[AgentRuntime, Writer, str]:
    """A run that FAILED after its step was held (the task hold's store write
    failed), its call still pending."""

    def broken(*_args: object, **_kwargs: object) -> list[str]:
        raise RuntimeError("the task store is down")

    monkeypatch.setattr(StoreTaskSource, "hold_claimed", broken)
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done("never")), writer)
    with pytest.raises(RuntimeError):
        runtime.send(world.session, "go")
    monkeypatch.undo()
    run = world.session.run()
    assert run is not None and run["status"] == "failed"
    return runtime, writer, str(run["id"])


def _interleave_after_first_read(
    monkeypatch: pytest.MonkeyPatch, interleave: Callable[[], None]
) -> None:
    """Run ``interleave`` right after the cancel first reads the pending
    record: another process's write landing in that window."""
    original = Session.pending_tool_record
    armed = [True]

    def hooked(self: Session) -> dict[str, Any] | None:
        record = original(self)
        if armed[0] and record is not None and record.get("held"):
            armed[0] = False
            interleave()
        return record

    monkeypatch.setattr(Session, "pending_tool_record", hooked)


def test_r4_a_new_run_begun_while_the_cancel_reads_is_never_overwritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    before = len(world.seen)

    def another_process() -> None:
        world.session.put_pending_tool_record(None)
        world.session.begin_run("run-Y", "chat", "anthropic", "claude-a")

    _interleave_after_first_read(monkeypatch, another_process)
    assert runtime.cancel(world.session, held_run) is CancelOutcome.NOT_RUNNING
    monkeypatch.undo()

    run = world.session.run()
    assert run is not None and run["id"] == "run-Y"
    assert "held_cancelled" not in run
    assert world.seen[before:] == []
    assert world.stored_record() is None


def test_r4_a_completion_that_lands_first_wins_and_the_cancel_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prism_harness.runtime import _settle_or_keep

    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    before = len(world.seen)

    def a_completion() -> None:
        record = world.session.pending_tool_record()
        assert record is not None
        for call in record["calls"]:
            call["status"], call["output"] = "done", "the doc"
        _settle_or_keep(world.session, record)

    _interleave_after_first_read(monkeypatch, a_completion)
    assert runtime.cancel(world.session, held_run) is CancelOutcome.NOT_RUNNING
    monkeypatch.undo()

    assert world.results_for("c1") == ["the doc"]
    assert world.seen[before:] == []
    run = world.session.run()
    assert run is not None and run["status"] == "failed"
    assert not run.get("held_cancelled")
    assert world.stored_record() is None


def test_r4_the_held_cancel_mark_lives_in_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)

    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK

    raw = world.session.state().get("run")
    assert isinstance(raw, dict) and "held_cancelled" not in raw
    assert _held_cancel_runs(world) == {held_run: True}
    run = world.session.run()
    assert run is not None and run["held_cancelled"] is True and run["status"] == "failed"


def test_r4_events_are_requested_then_settled_then_held_tools_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    order: list[str] = []

    def watch(event: HarnessEvent) -> None:
        if isinstance(event, RunCancelRequested):
            # Only once the settle has returned: the calls are settled and
            # the mark is written.
            run = world.session.run()
            assert run is not None and run.get("held_cancelled") is True
            order.append("requested:" + str(world.results_for("c1")))
        elif isinstance(event, HeldToolsCancelled):
            order.append("held:" + str(world.results_for("c1")))

    world.events.listen(watch)
    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK

    assert order == [
        "requested:['Tool call was interrupted, it may have run']",
        "held:['Tool call was interrupted, it may have run']",
    ]


def test_r4_a_busy_session_lock_raises_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    before = len(world.seen)
    record_before = world.stored_record()
    acquired, release = threading.Event(), threading.Event()

    def hold(_live: Session) -> None:
        acquired.set()
        assert release.wait(timeout=10)

    holder = threading.Thread(target=lambda: world.session.lock(hold, 30, 0))
    holder.start()
    try:
        assert acquired.wait(timeout=20)
        with pytest.raises(HarnessError) as refused:
            runtime.cancel(world.session, held_run)
        assert refused.value.code == "session_locked"
    finally:
        release.set()
        holder.join(timeout=10)

    assert world.seen[before:] == []
    assert world.stored_record() == record_before
    run = world.session.run()
    assert run is not None and run["status"] == "failed" and not run.get("held_cancelled")
    assert _held_cancel_runs(world) == {}

    # Nothing was written, so calling it again succeeds.
    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK
    assert _held_cancel_runs(world) == {held_run: True}
    assert world.results_for("c1") == ["Tool call was interrupted, it may have run"]


def test_r5_held_cancel_marks_are_bounded_to_the_last_twenty_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PHP bounds the marks to RUN_HISTORY (20). One mark per cancelled run,
    never pruned, would grow the store without bound."""
    world = World()
    cancelled: list[str] = []
    for _ in range(23):
        runtime, _writer, held_run = _ended_holding(world, monkeypatch)
        assert runtime.cancel(world.session, held_run) is CancelOutcome.OK
        cancelled.append(held_run)

    assert list(_held_cancel_runs(world)) == cancelled[3:]
    store = FileSessionStore(world.directory)
    for dropped in cancelled[:3]:
        assert store.get(f"{world.session.key()}:held-cancel:{dropped}") is None
    run = world.session.run()
    assert run is not None and run["id"] == cancelled[-1] and run["held_cancelled"] is True


def test_r5_a_failed_settle_writes_no_mark_and_emits_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prism_harness.runtime as runtime_module

    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    before = len(world.seen)
    original = runtime_module.__dict__["_record_in_run"]
    failed = [False]

    def fails_once(*args: Any, **kwargs: Any) -> Any:
        if not failed[0]:
            failed[0] = True
            raise OSError("the thread store is down")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "_record_in_run", fails_once)
    with pytest.raises(OSError):
        runtime.cancel(world.session, held_run)

    assert failed[0]
    assert _held_cancel_runs(world) == {}
    assert world.seen[before:] == []
    run = world.session.run()
    assert run is not None and not run.get("held_cancelled")

    # A completion that lands later settles the call; no mark appears.
    record = world.session.pending_tool_record()
    assert record is not None and record.get("held")
    for call in record["calls"]:
        call["status"], call["output"] = "done", "the doc"
    runtime_module._settle_or_keep(world.session, record)
    monkeypatch.undo()
    assert world.results_for("c1") == ["the doc"]
    assert _held_cancel_runs(world) == {}
    run = world.session.run()
    assert run is not None and not run.get("held_cancelled")


def test_r5_a_run_that_failed_after_classification_is_cancelled_as_ended_holding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    writer = Writer()
    runtime = world.runtime(Script(calls(("c1", DOC)), done()), writer)
    held = runtime.send(world.session, "go")
    run_id = held.run_id
    assert run_id is not None
    before = len(world.seen)

    def it_failed() -> None:
        world.session.fail_run(run_id, "the worker died")

    _interleave_after_first_read(monkeypatch, it_failed)
    assert runtime.cancel(world.session, run_id) is CancelOutcome.OK
    monkeypatch.undo()

    kinds = [HarnessEvents.to_dict(event) for event in world.seen[before:]]
    assert [(event["type"], event.get("state")) for event in kinds] == [
        ("run.cancel_requested", "ended_holding"),
        ("run.pending_tool_settled", None),
        ("run.held_tools_cancelled", None),
    ]
    run = world.session.run()
    assert run is not None and run["status"] == "failed" and run["held_cancelled"] is True


def test_r5_a_reused_run_id_never_inherits_a_held_cancel_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK
    world.session.put_pending_tool_record(None)

    world.session.lock(
        lambda live: live.begin_run(held_run, "chat", "anthropic", "claude-a").fail_run(
            held_run, "again"
        ),
        30,
        0,
    )

    assert held_run not in _held_cancel_runs(world)
    run = world.session.run()
    assert run is not None and run["id"] == held_run and run["status"] == "failed"
    assert "held_cancelled" not in run


def _marked_ended_run(world: World, monkeypatch: pytest.MonkeyPatch) -> str:
    """A run whose held tools were cancelled after it ended, its cancelled
    record dropped so the session is free for another run."""
    runtime, _writer, held_run = _ended_holding(world, monkeypatch)
    assert runtime.cancel(world.session, held_run) is CancelOutcome.OK
    world.session.put_pending_tool_record(None)
    return held_run


def test_r6_a_read_only_view_cannot_begin_a_run_or_clear_a_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    held_run = _marked_ended_run(world, monkeypatch)

    def begin(view: Session) -> None:
        view.begin_run(held_run, "chat", "anthropic", "claude-a")

    with pytest.raises(ValueError, match="read-only"):
        world.session.resolve_read_only("chat", begin)

    assert _held_cancel_runs(world) == {held_run: True}
    run = world.session.run()
    assert run is not None and run["id"] == held_run and run["held_cancelled"] is True


def test_r6_a_provisional_start_of_a_marked_id_clears_it_only_once_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    held_run = _marked_ended_run(world, monkeypatch)

    world.session.begin_run(held_run, "chat", "anthropic", "claude-a", provisional=True)
    # A provisional start writes nothing beyond its own marked records: the
    # held-cancel mark stays until the start is confirmed.
    assert _held_cancel_runs(world) == {held_run: True}

    world.session.thread().record([{"type": "user", "content": "the task"}], held_run)
    world.session.confirm_child_start(held_run)

    assert _held_cancel_runs(world) == {}
    world.session.fail_run(held_run, "again")
    run = world.session.run()
    assert run is not None and run["id"] == held_run and "held_cancelled" not in run


def test_r6_a_confirmed_start_whose_housekeeping_never_ran_inherits_no_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmation is READ from the thread; the housekeeping write is best
    effort. A start confirmed by its task row alone still reads no mark."""
    world = World()
    held_run = _marked_ended_run(world, monkeypatch)

    world.session.begin_run(held_run, "chat", "anthropic", "claude-a", provisional=True)
    world.session.thread().record([{"type": "user", "content": "the task"}], held_run)
    world.session.fail_run(held_run, "again")

    run = world.session.run()
    assert run is not None and run["id"] == held_run and run["status"] == "failed"
    assert "held_cancelled" not in run
