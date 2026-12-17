"""G-479: a linked CHILD whose approved call the policy now refuses (the parent
revoked the grant while the child was parked) FAILS CLOSED.

It fails with call_not_authorized, makes no further provider request and runs
no handler, so no other offered tool runs, then or on a later resume. A child
is known by its DURABLE link, never by a run context: here the host resumes it
with none. A top-level session keeps "Not run" and continues (out of scope).

Entered where a host enters (record_approval + send on the child session, no
RunContext) and observed at the provider client and the tool handlers.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    HarnessEvents,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    RunBudget,
    RunContext,
    Session,
    SubagentResult,
    SubagentRunner,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)


@dataclass
class World:
    granted: bool = True
    requests: int = 0
    handlers: dict[str, int] = field(default_factory=lambda: {"lookup": 0, "other": 0})
    events: list[Any] = field(default_factory=list)


class _Probe:
    def __init__(self, name: str, world: World) -> None:
        self.name = name
        self._world = world

    def handle(self, args: dict[str, Any]) -> Any:
        self._world.handlers[self.name] += 1
        return "ran:" + self.name


def _setup(
    gated: list[str],
    first: list[str],
    on_first: Callable[[World], None] | None = None,
    later: list[LlmResponse] | None = None,
) -> tuple[World, ModeRegistry, PrismHarness, AgentRuntime, Session]:
    world = World()

    def client(_request: Any) -> LlmResponse:
        world.requests += 1
        if world.requests == 1:
            if on_first is not None:
                on_first(world)
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(f"c-{name}", name, {}) for name in first],
            )
        if later is not None:
            return later.pop(0) if later else LlmResponse(text="done", finish_reason="stop")
        if world.requests == 2:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c-other-2", "other", {})],
            )
        return LlmResponse(text="done", finish_reason="stop")

    modes = ModeRegistry(
        {
            "default": "lead",
            "modes": {
                "lead": {
                    "system_prompt": "Lead.",
                    "tools": ["lookup", "other"],
                    "max_steps": 8,
                    "requires_approval": gated,
                    "subagents": {"worker": {"mode": "work", "max_steps": 6}},
                },
                "work": {
                    "system_prompt": "Work.",
                    "tools": ["lookup", "other"],
                    "max_steps": 8,
                    "requires_approval": gated,
                },
            },
        }
    )
    # Only `lookup` is revoked: `other` stays permitted, so its not running is
    # the failed child's doing, not the policy's.
    authorizer = ToolAuthorizer(
        enabled=True,
        offer=lambda session, tool: True,
        call=lambda session, tool, args: tool.name != "lookup" or world.granted,
    )
    directory = tempfile.mkdtemp(prefix="g479-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    events = HarnessEvents()
    events.listen(world.events.append)
    runtime = AgentRuntime(
        client=client,
        modes=modes,
        tools=ToolRegistry().register(_Probe("lookup", world)).register(_Probe("other", world)),
        authorizer=authorizer,
        events=events,
    )
    parent = harness.for_(Participant("User", 1)).session("support")
    parent.using_mode("lead").using_provider("anthropic").using_model("m")
    return world, modes, harness, runtime, parent


def _pending_ids(session: Session) -> list[str]:
    rows = [m.message for m in session.thread().messages()]
    parked = next((m for m in reversed(rows) if m.get("tool_approval_requests")), None)
    return [r["approval_id"] for r in (parked or {}).get("tool_approval_requests", [])]


def _delegate(
    modes: ModeRegistry, harness: PrismHarness, runtime: AgentRuntime, parent: Session
) -> SubagentResult:
    subagent = modes.resolve("lead").subagents["worker"]
    return SubagentRunner(harness, runtime).run(
        subagent, parent, RunContext.root("root", RunBudget(8)), "root", "go"
    )


def _revoke_and_resume(
    world: World, modes: ModeRegistry, harness: PrismHarness, runtime: AgentRuntime, parent: Session
) -> tuple[Callable[[], Session], list[str], int, int, BaseException | None, str | None]:
    """Park the child on its gated calls, revoke `lookup`, approve every call,
    resume as the host with no context."""
    _delegate(modes, harness, runtime, parent)
    subagent = modes.resolve("lead").subagents["worker"]

    def child() -> Session:
        return harness.for_(parent.participant).session(subagent.scope_under(parent.scope))

    ids = _pending_ids(child())
    before, seen = world.requests, len(world.events)
    world.granted = False
    for approval_id in ids:
        record_approval(child(), approval_id, True)
    threw: BaseException | None = None
    finish: str | None = None
    try:
        finish = runtime.send(child(), "").finish_reason
    except HarnessError as error:
        threw = error
    return child, ids, before, seen, threw, finish


def test_a_host_resuming_the_parked_child_without_context_fails_closed() -> None:
    world, modes, harness, runtime, parent = _setup(["lookup"], ["lookup"])
    child, ids, before, seen, threw, finish = _revoke_and_resume(
        world, modes, harness, runtime, parent
    )

    assert len(ids) == 1 and before == 1
    assert finish is None
    assert isinstance(threw, HarnessError) and threw.code == "call_not_authorized"
    # No further provider request and no handler: `other` never runs.
    assert world.requests - before == 0
    assert world.handlers == {"lookup": 0, "other": 0}
    # The child's run failed, and said so with the harness's code only.
    assert (child().run() or {}).get("status") == "failed"
    after = world.events[seen:]
    failed = [e for e in after if e.type == "run.failed"]
    assert len(failed) == 1 and "call_not_authorized" in failed[0].failure
    assert not any(e.type == "run.finished" for e in after)
    # Not stuck: a new message runs again (the scripted client answers it
    # with a call to `other`, then stops).
    world.granted = True
    runtime.send(child(), "again")
    assert world.requests - before == 2
    assert world.handlers == {"lookup": 0, "other": 1}


def test_no_later_call_of_the_step_runs_now_or_on_a_later_resume() -> None:
    world, modes, harness, runtime, parent = _setup(["lookup", "other"], ["lookup", "other"])
    child, ids, before, _, threw, _ = _revoke_and_resume(world, modes, harness, runtime, parent)

    assert len(ids) == 2
    assert isinstance(threw, HarnessError) and threw.code == "call_not_authorized"
    assert world.requests - before == 0
    assert world.handlers == {"lookup": 0, "other": 0}
    # A host resuming again finds nothing approved left to run.
    try:
        runtime.send(child(), "")
    except HarnessError:
        pass
    assert world.handlers == {"lookup": 0, "other": 0}
    rows = json.dumps([m.message for m in child().thread().messages()])
    assert "Not run: this call to lookup is not authorized." in rows


def test_a_delegation_whose_grant_is_revoked_mid_run_fails_at_the_refused_call() -> None:
    def revoke(world: World) -> None:
        world.granted = False

    world, modes, harness, runtime, parent = _setup([], ["lookup", "other"], revoke)
    result = _delegate(modes, harness, runtime, parent)

    assert world.requests == 1
    assert world.handlers == {"lookup": 0, "other": 0}
    assert result.outcome == "failed"
    assert "call_not_authorized" in result.text


def test_a_top_level_session_is_unchanged() -> None:
    world, _, _, runtime, parent = _setup(["lookup"], ["lookup"])
    runtime.send(parent, "go")
    ids = _pending_ids(parent)
    assert len(ids) == 1
    world.granted = False
    record_approval(parent, ids[0], True)
    response = runtime.send(parent, "")

    assert response.finish_reason == "stop"
    assert world.requests == 3
    assert world.handlers == {"lookup": 0, "other": 1}
    rows = json.dumps([m.message for m in parent.thread().messages()])
    assert "Not run: this call to lookup is not authorized." in rows


# G-492: a later host send to a child that failed on a policy refusal is a NEW
# turn. (a) The failed run stays failed: no later event names its run id, and
# the new turn has a distinct run id. (b) In the new turn a model re-calling
# the revoked tool is refused by the policy, and the step's later calls do not
# run on their consumed approvals: they park for a fresh approval. 0 handlers.
# (c) A model that just answers lets the new run complete on its own.


def _calls(*names: str) -> LlmResponse:
    return LlmResponse(
        text="",
        finish_reason="tool_calls",
        tool_calls=[LlmToolCall(f"n-{name}", name, {}) for name in names],
    )


@dataclass
class Failed:
    world: World
    runtime: AgentRuntime
    child: Callable[[], Session]
    ids: list[str]
    failed_run_id: str
    mark: int

    def named(self) -> list[Any]:
        return [
            e
            for e in self.world.events[self.mark :]
            if getattr(e, "run_id", None) == self.failed_run_id
        ]


def _failed(later: list[LlmResponse], gated: list[str] | None = None) -> Failed:
    gated = ["lookup", "other"] if gated is None else gated
    world, modes, harness, runtime, parent = _setup(gated, gated, later=later)
    child, ids, _, seen, threw, _ = _revoke_and_resume(world, modes, harness, runtime, parent)
    assert isinstance(threw, HarnessError) and threw.code == "call_not_authorized"
    failure = next(e for e in world.events[seen:] if e.type == "run.failed")
    run = child().run() or {}
    assert run.get("id") == failure.run_id and run.get("status") == "failed"
    return Failed(world, runtime, child, ids, failure.run_id, len(world.events))


@pytest.mark.parametrize("prompt", ["", "again"])
def test_a_send_after_the_failure_is_a_new_run_that_completes_and_the_failed_run_stays_failed(
    prompt: str,
) -> None:
    f = _failed([LlmResponse(text="done", finish_reason="stop")])
    response = f.runtime.send(f.child(), prompt)

    assert response.finish_reason == "stop"
    assert response.run_id != f.failed_run_id
    run = f.child().run() or {}
    assert run.get("id") == response.run_id and run.get("status") == "completed"
    # Nothing later names the failed run: its terminal event stands.
    assert f.named() == []
    assert f.world.handlers == {"lookup": 0, "other": 0}


def test_the_new_turn_re_calling_the_revoked_tool_parks_for_a_fresh_approval() -> None:
    f = _failed([_calls("lookup", "other")])
    response = f.runtime.send(f.child(), "again")

    assert response.finish_reason == "awaiting_approval"
    assert response.run_id != f.failed_run_id
    fresh = _pending_ids(f.child())
    assert len(fresh) == 2 and not set(fresh) & set(f.ids)
    assert f.world.handlers == {"lookup": 0, "other": 0}
    assert f.named() == []
    # A resume with no new decision runs nothing on the consumed approvals.
    try:
        f.runtime.send(f.child(), "")
    except HarnessError:
        pass
    assert f.world.handlers == {"lookup": 0, "other": 0}


def test_approving_the_re_call_while_still_revoked_fails_the_new_run_too() -> None:
    f = _failed([_calls("lookup", "other")])
    f.runtime.send(f.child(), "again")
    for approval_id in _pending_ids(f.child()):
        record_approval(f.child(), approval_id, True)
    requests = f.world.requests
    with pytest.raises(HarnessError) as raised:
        f.runtime.send(f.child(), "")

    assert raised.value.code == "call_not_authorized"
    assert f.world.requests == requests
    assert f.world.handlers == {"lookup": 0, "other": 0}
    run = f.child().run() or {}
    assert run.get("status") == "failed" and run.get("id") != f.failed_run_id
    assert f.named() == []


def test_a_re_call_of_the_revoked_tool_that_needs_no_approval_is_refused() -> None:
    # `other` is the gated one here, so the child parks on it; the new turn
    # calls `lookup`, which no person is asked about: the policy refuses it.
    world, modes, harness, runtime, parent = _setup(
        ["other"], ["other"], later=[_calls("lookup", "other")]
    )
    _delegate(modes, harness, runtime, parent)
    subagent = modes.resolve("lead").subagents["worker"]
    child = harness.for_(parent.participant).session(subagent.scope_under(parent.scope))
    world.granted = False
    with pytest.raises(HarnessError) as raised:
        runtime.send(child, "again")

    assert raised.value.code == "call_not_authorized"
    assert world.handlers == {"lookup": 0, "other": 0}


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("network access refused")

    monkeypatch.setattr(socket.socket, "connect", refuse)
