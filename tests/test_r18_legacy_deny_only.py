"""A step parked with no offer record the harness can verify can only be
denied on resume.

Approving such a step is refused ``offer_probe_required`` when the approval
is made (nothing written, nothing run), and its resume is refused the same
way while no call of it is denied. When at
least one of its calls is denied, the resume records the outcomes and moves
on:

- no handler runs, in any mix of decisions: an approved sibling gets a
  not-run outcome, never its handler;
- every open call of the step gets exactly one outcome, in ONE write, and the
  step is closed: it never later resumes into an approval;
- the write is fenced by the run's lease: a holder whose lease was taken
  writes nothing;
- the events are ToolDenied only; ToolApproved never fires for the step.
"""

from __future__ import annotations

import copy
import tempfile
from typing import Any

import pytest
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    HarnessEvents,
    LlmRequest,
    LlmResponse,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)
from prism_harness.failures import harness_code

NO_RESPONSE = "No approval response provided"
MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["x", "y"]}},
    }
)


class World:
    def __init__(self) -> None:
        directory = tempfile.mkdtemp(prefix="prism-legacy-deny-")
        self.counts: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        self.events: list[object] = []
        self.harness = PrismHarness(
            drivers={"f": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "f", "durable": "f"},
            runtime=self.runtime(),
        )

    def session(self) -> Any:
        return (
            self.harness.for_(Participant("User", 1))
            .session("p")
            .using_mode("m")
            .using_provider("openai")
            .using_model("x")
        )

    def runtime(self) -> AgentRuntime:
        tools = ToolRegistry()
        for name in ("x", "y", "z"):
            tools.register(CountingTool(name, self.counts))

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            return LlmResponse(text="moved on", finish_reason="stop")

        runtime = AgentRuntime(client=client, modes=MODES, tools=tools)
        bus = HarnessEvents()
        bus.listen(self.events.append)
        runtime._events = bus
        return runtime

    def park(self, ungated: bool = False) -> None:
        """A host's step (no offer record): two gated calls, x and y, and
        optionally an ungated call z with no outcome."""
        calls = [
            {"id": "c1", "name": "x", "arguments": {}},
            {"id": "c2", "name": "y", "arguments": {}},
        ]
        if ungated:
            calls.append({"id": "c3", "name": "z", "arguments": {}})
        self.session().thread().record(
            [
                {"type": "user", "content": "go"},
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": calls,
                    "tool_approval_requests": [
                        {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1},
                        {"approval_id": "a2", "tool_call_id": "c2", "arguments_format": 1},
                    ],
                },
            ]
        )
        # An earlier version's park: no record of the calls no source
        # supplied, by a direct store edit.
        thread = self.session().thread()
        document = self.document()
        for entry in document["messages"]:
            entry["message"].pop("harness_unsupplied", None)
        thread._store.put(thread._key, document)

    def decide(self, decisions: dict[str, bool | None]) -> None:
        """Each decision as a person makes it. An approval of this step is
        refused when it is made, ``offer_probe_required``, with nothing
        written: the step can only be denied."""
        for approval, approved in decisions.items():
            if approved is None:
                continue
            if not approved:
                record_approval(self.session(), approval, False, "no")
                continue
            before = self.document()
            with pytest.raises(HarnessError) as refused:
                record_approval(self.session(), approval, True)
            assert harness_code(refused.value) == "offer_probe_required"
            assert self.document() == before

    def document(self) -> Any:
        thread = self.session().thread()
        return copy.deepcopy(thread._store.get(thread._key))

    def outcomes(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for row in self.session().thread().rows():
            if row.get("type") == "tool_result":
                for entry in row.get("tool_results", []):
                    found.setdefault(entry["tool_call_id"], []).append(entry["result"])
        return found

    def named(self, kind: str) -> list[object]:
        return [event for event in self.events if type(event).__name__ == kind]


MIXES: dict[str, dict[str, bool | None]] = {
    "deny-approve": {"a1": False, "a2": True},
    "approve-deny": {"a1": True, "a2": False},
    "deny-deny": {"a1": False, "a2": False},
    "deny-undecided": {"a1": False, "a2": None},
}


def _expected(decision: bool | None) -> str:
    # An approval was refused when it was made, so its call has no decision.
    return "no" if decision is False else NO_RESPONSE


@pytest.mark.parametrize("mix", list(MIXES))
def test_a_denial_closes_the_step_with_no_handler_run_and_the_run_moves_on(mix: str) -> None:
    world = World()
    world.park()
    world.decide(MIXES[mix])

    response = world.runtime().send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {
        "c1": [_expected(MIXES[mix]["a1"])],
        "c2": [_expected(MIXES[mix]["a2"])],
    }
    assert response.pending_approvals == []
    assert len(world.requests) == 1  # moved on: one model step


def test_an_ungated_open_call_gets_its_one_outcome_in_the_same_write() -> None:
    world = World()
    world.park(ungated=True)
    world.decide({"a1": False, "a2": True})
    before = len(world.document()["messages"])

    world.runtime().send(world.session(), "")

    assert world.counts == {}
    outcomes = world.outcomes()
    assert sorted(outcomes) == ["c1", "c2", "c3"]
    assert all(len(results) == 1 for results in outcomes.values())
    rows = [entry["message"] for entry in world.document()["messages"][before:]]
    answering = [row for row in rows if row.get("type") == "tool_result"]
    assert len(answering) == 1  # one write holds every outcome
    assert {entry["tool_call_id"] for entry in answering[0]["tool_results"]} == {
        "c1",
        "c2",
        "c3",
    }


def test_the_closed_step_never_later_resumes_into_an_approval() -> None:
    world = World()
    world.park()
    world.decide({"a1": False, "a2": None})
    world.runtime().send(world.session(), "")
    try:
        record_approval(world.session(), "a2", True)
    except HarnessError:
        pass
    try:
        world.runtime().send(world.session(), "")
    except HarnessError:
        pass

    assert world.counts == {}
    assert world.named("ToolApproved") == []
    assert all(len(results) == 1 for results in world.outcomes().values())


@pytest.mark.parametrize(
    "decisions",
    [{"a1": True, "a2": True}, {"a1": None, "a2": None}, {"a1": True, "a2": None}],
    ids=["approve-only", "undecided", "approve-undecided"],
)
def test_a_step_with_no_denial_is_still_refused_and_writes_nothing(
    decisions: dict[str, bool | None],
) -> None:
    world = World()
    world.park()
    world.decide(decisions)
    before = world.document()

    with pytest.raises(HarnessError) as refused:
        world.runtime().send(world.session(), "")

    assert harness_code(refused.value) == "offer_probe_required"
    assert world.document()["messages"] == before["messages"]
    assert world.counts == {}
    assert world.requests == []


def test_a_holder_whose_lease_was_taken_writes_no_denial() -> None:
    world = World()
    world.park()
    world.decide({"a1": False, "a2": True})
    before = world.document()
    session = world.session()
    store = session.thread()._store
    lease_key = f"{session.key()}:lease"
    locks = session._lock_store
    fired: list[bool] = []

    for name in ("put", "put_if_lease"):
        real = getattr(store, name)

        def hooked(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            key, payload = args[0], args[1]
            answers = (
                any(
                    isinstance(entry, dict)
                    and isinstance(entry.get("message"), dict)
                    and entry["message"].get("type") == "tool_result"
                    and entry["message"].get("tool_results")
                    for entry in payload.get("messages", [])
                )
                if isinstance(payload, dict)
                else False
            )
            if key.endswith(":thread") and answers and not fired:
                fired.append(True)
                locks.put(lease_key, {"token": "other-worker"})
            return _real(*args, **kwargs)

        setattr(store, name, hooked)

    with pytest.raises(HarnessError) as lost:
        world.runtime().send(session, "")

    assert fired
    assert harness_code(lost.value) == "session_lock_lost"
    assert world.document()["messages"] == before["messages"]
    assert world.counts == {}
    assert world.requests == []


def test_the_events_are_tool_denied_only() -> None:
    world = World()
    world.park()
    world.decide({"a1": False, "a2": True})

    world.runtime().send(world.session(), "")

    assert world.named("ToolApproved") == []
    denied = world.named("ToolDenied")
    assert sorted(getattr(event, "tool", "") for event in denied) == ["x", "y"]
