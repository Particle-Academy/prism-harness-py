"""G-500: a linked child parks on three gated calls (B, C, D). B's grant is
revoked, every call is approved, and resume 1 fails the run at B. The durable
write of the step's answers then FAILS (a store fault), so C and D are left
with approvals and no answer. A later send must still not run C or D on
approvals that failed run consumed: whether they may run is decided by the run
they were decided into, never by whether the answers landed.

Item 2: a later call of the step the PERSON already denied keeps that denial
when an earlier call's grant is revoked: its one decision event is the
person's tool_denied, never relabelled 'policy', and no extra policy event is
emitted for it.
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
    SubagentRunner,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
)

NAMES = ["lookup", "other", "extra"]


class FaultyStore(FileSessionStore):
    """A file store whose writes of the step's answers fail while armed."""

    armed = False
    faults = 0

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        if self.armed and "is not authorized" in json.dumps(payload):
            self.faults += 1
            raise OSError("store fault")
        super().put(key, payload, ttl_seconds)


@dataclass
class World:
    granted: bool = True
    requests: int = 0
    handlers: dict[str, int] = field(default_factory=lambda: dict.fromkeys(NAMES, 0))
    events: list[Any] = field(default_factory=list)


@dataclass
class Resumed:
    world: World
    store: FaultyStore
    runtime: AgentRuntime
    child: Callable[[], Session]
    ids: list[str]
    first: BaseException | None
    resumed: list[Any]


class _Probe:
    def __init__(self, name: str, world: World) -> None:
        self.name = name
        self._world = world

    def handle(self, args: dict[str, Any]) -> Any:
        self._world.handlers[self.name] += 1
        return "ran:" + self.name


def _world(fault: bool = True, deny: tuple[str, ...] = ()) -> Resumed:
    world = World()

    def client(_request: Any) -> LlmResponse:
        world.requests += 1
        if world.requests == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(f"c-{name}", name, {}) for name in NAMES],
            )
        return LlmResponse(text="done", finish_reason="stop")

    modes = ModeRegistry(
        {
            "default": "lead",
            "modes": {
                "lead": {
                    "system_prompt": "Lead.",
                    "tools": NAMES,
                    "max_steps": 8,
                    "subagents": {"worker": {"mode": "work", "max_steps": 6}},
                },
                "work": {
                    "system_prompt": "Work.",
                    "tools": NAMES,
                    "max_steps": 8,
                    "requires_approval": NAMES,
                },
            },
        }
    )
    authorizer = ToolAuthorizer(
        enabled=True,
        offer=lambda session, tool: True,
        call=lambda session, tool, args: tool.name != "lookup" or world.granted,
    )
    store = FaultyStore(tempfile.mkdtemp(prefix="g500-"))
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: store},
        stores={"ephemeral": "files", "durable": "files"},
    )
    events = HarnessEvents()
    events.listen(world.events.append)
    registry = ToolRegistry()
    for name in NAMES:
        registry.register(_Probe(name, world))
    runtime = AgentRuntime(
        client=client, modes=modes, tools=registry, authorizer=authorizer, events=events
    )
    parent = harness.for_(Participant("User", 1)).session("support")
    parent.using_mode("lead").using_provider("anthropic").using_model("m")
    subagent = modes.resolve("lead").subagents["worker"]
    SubagentRunner(harness, runtime).run(
        subagent, parent, RunContext.root("root", RunBudget(8)), "root", "go"
    )

    def child() -> Session:
        return harness.for_(parent.participant).session(subagent.scope_under(parent.scope))

    rows = [m.message for m in child().thread().messages()]
    parked = next(m for m in reversed(rows) if m.get("tool_approval_requests"))
    ids = [r["approval_id"] for r in parked["tool_approval_requests"]]

    # Revoke B, approve B, C and D (or deny those named), and fail the
    # answers' write on resume 1.
    world.granted = False
    for name, approval_id in zip(NAMES, ids, strict=True):
        denied = name in deny
        record_approval(child(), approval_id, not denied, "not this one" if denied else None)
    mark = len(world.events)
    store.armed = fault
    first: BaseException | None = None
    try:
        runtime.send(child(), "")
    except Exception as error:  # noqa: BLE001 - the fault or the refusal
        first = error
    store.armed = False
    return Resumed(world, store, runtime, child, ids, first, world.events[mark:])


@pytest.mark.parametrize("prompt", ["", "again"])
def test_a_later_send_runs_none_of_the_approvals_the_failed_run_consumed(prompt: str) -> None:
    w = _world()

    assert len(w.ids) == 3
    # The fault was hit, and resume 1 failed (on the fault or the refusal).
    assert w.store.faults > 0
    assert w.first is not None
    assert w.world.handlers == dict.fromkeys(NAMES, 0)
    assert (w.child().run() or {}).get("status") == "failed"

    for later in (prompt, ""):
        try:
            w.runtime.send(w.child(), later)
        except HarnessError:
            pass

    assert w.world.handlers == dict.fromkeys(NAMES, 0)
    if prompt == "":
        rows = json.dumps([m.message for m in w.child().thread().messages()])
        assert "Not run: the run this approval was decided into ended failed." in rows


def test_a_person_denial_in_the_failed_step_stays_a_person_denial() -> None:
    w = _world(fault=False, deny=("other",))
    decisions = [
        f"{e.type}:{e.tool}:{e.decided_by}"
        for e in w.resumed
        if e.type in ("tool_denied", "tool_approved")
    ]

    assert isinstance(w.first, HarnessError) and w.first.code == "call_not_authorized"
    assert w.world.handlers == dict.fromkeys(NAMES, 0)
    assert decisions == [
        "tool_approved:lookup:person",
        "tool_denied:other:person",
        "tool_denied:extra:policy",
    ]
    results = [
        result
        for m in w.child().thread().messages()
        for result in m.message.get("tool_results") or []
    ]
    assert next(r for r in results if r.get("tool_name") == "other")["result"] == "not this one"


def test_an_approval_recorded_after_a_run_failed_on_its_ungated_batch_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an approval decided INTO the failed run is refused (G-500): a run
    that fails writing its ungated batch's results consumed no decision, so a
    gated call approved after it runs, once (TS review-r16 U2)."""
    from test_concurrent_supersede import Hooked
    from test_repeated_call_ids import say
    from test_review_r15_items import _failing_ungated_write

    from prism_harness.thread_rows import pending_approval_ids

    world = Hooked()
    say(world, ("u1", "lookup", {"n": 5}), ("c1", "echo", {"n": 1}))
    _failing_ungated_write(monkeypatch)
    with pytest.raises(OSError):
        world.runtime.send(world.root(), "Go")
    for approval in pending_approval_ids(world.fresh().root().thread().rows()):
        record_approval(world.fresh().root(), approval, True)
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")

    assert world.ran_with.count(("lookup", {"n": 5})) == 1
    assert world.ran_with.count(("echo", {"n": 1})) == 1
