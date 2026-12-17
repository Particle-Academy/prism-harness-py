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
import re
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


def _world(
    fault: bool = True,
    deny: tuple[str, ...] = (),
    names: list[str] | None = None,
    revoked: str = "lookup",
) -> Resumed:
    names = NAMES if names is None else names
    world = World(handlers=dict.fromkeys(names, 0))

    def client(_request: Any) -> LlmResponse:
        world.requests += 1
        if world.requests == 1:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall(f"c-{name}", name, {}) for name in names],
            )
        return LlmResponse(text="done", finish_reason="stop")

    modes = ModeRegistry(
        {
            "default": "lead",
            "modes": {
                "lead": {
                    "system_prompt": "Lead.",
                    "tools": names,
                    "max_steps": 8,
                    "subagents": {"worker": {"mode": "work", "max_steps": 6}},
                },
                "work": {
                    "system_prompt": "Work.",
                    "tools": names,
                    "max_steps": 8,
                    "requires_approval": names,
                },
            },
        }
    )
    authorizer = ToolAuthorizer(
        enabled=True,
        offer=lambda session, tool: True,
        call=lambda session, tool, args: tool.name != revoked or world.granted,
    )
    store = FaultyStore(tempfile.mkdtemp(prefix="g500-"))
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: store},
        stores={"ephemeral": "files", "durable": "files"},
    )
    events = HarnessEvents()
    events.listen(world.events.append)
    registry = ToolRegistry()
    for name in names:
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
    for name, approval_id in zip(names, ids, strict=True):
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
        assert "Not run: the run this call was approved in ended failed." in rows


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


def test_an_approval_asked_by_a_run_that_failed_on_its_ungated_batch_never_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run that ASKED the approval ended failed, so the approval ends with
    it and the gated call never runs (G-500, the reference's rule: fail closed
    for a top-level run too; TS review-r16 U2). Before G-500 it ran here."""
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
    assert world.ran_with.count(("echo", {"n": 1})) == 0


def test_a_missing_run_record_fails_closed() -> None:
    """The record of the run an approval was decided into is missing or aged
    out (G-500): the resume fails closed, and C and D never run."""
    w = _world()
    assert w.store.faults > 0
    key = w.child().key()
    w.store.forget(f"{key}:run-trees")
    try:
        w.runtime.send(w.child(), "")
    except HarnessError:
        pass

    assert w.world.handlers == dict.fromkeys(NAMES, 0)
    # The failed run is still in the slot (it failed), or no run accounts for
    # the approvals: either refusal, as the reference allows.
    rows = json.dumps([m.message for m in w.child().thread().messages()])
    assert (
        "Not run: the run this call was approved in ended failed." in rows
        or "Not run: the run this call was approved in cannot be accounted for." in rows
    )


def test_finding_2_alpha_bravo_charlie_delta() -> None:
    """The scenario of the reference: alpha approved, bravo approved then
    revoked, charlie denied by the host, delta approved. The resume is a NEW
    run that fails: only delta gets a policy tool_denied; bravo gets none, and
    charlie keeps the person denial."""
    w = _world(
        fault=False,
        names=["alpha", "bravo", "charlie", "delta"],
        revoked="bravo",
        deny=("charlie",),
    )
    started = [e.run_id for e in w.world.events if e.type == "run.started"]
    failed = next(e for e in w.resumed if e.type == "run.failed")

    assert isinstance(w.first, HarnessError) and w.first.code == "call_not_authorized"
    assert failed.run_id not in started[:1]
    results = {
        r["tool_name"]: r["result"]
        for m in w.child().thread().messages()
        for r in m.message.get("tool_results") or []
    }
    assert results == {
        "alpha": "ran:alpha",
        "bravo": "Not run: this call to bravo is not authorized.",
        "charlie": "not this one",
        "delta": (
            "Not run: an earlier call in this step was refused by the tool"
            " authorization policy, and the subagent run ended."
        ),
    }
    denied = [e for e in w.resumed if e.type == "tool_denied"]
    assert [e for e in denied if e.tool == "bravo"] == []
    assert [e.tool for e in denied if e.decided_by == "policy"] == ["delta"]
    policy = HarnessEvents.to_dict(next(e for e in denied if e.tool == "delta"))
    digest = policy.pop("args_digest")
    assert isinstance(digest, str) and re.fullmatch("sha256:[0-9a-f]{64}", digest)
    assert policy == {
        "type": "tool_denied",
        "run_id": failed.run_id,
        "session_key": w.child().key(),
        "policy_revision": "",
        "server": None,
        "tool": "delta",
        "decided_by": "policy",
        "harness_agent": None,
    }
    assert [e.type for e in w.resumed if e.type.startswith("run.")][-1] == "run.failed"
    print(
        "G500-PY-RESUME "
        + json.dumps(
            [
                e.type + (f":{e.tool}:{e.decided_by}" if hasattr(e, "decided_by") else "")
                for e in w.resumed
            ]
        )
    )
