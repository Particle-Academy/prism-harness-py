"""A step parked with no offer record, as an earlier version stored it.

What was supplied then is not known, so each call follows its own decision:

- an approved call runs once; a denied one, and one without an answer, never;
- every decided or unanswered call gets exactly one outcome, all in ONE write,
  and the step is closed: it never later resumes into an approval;
- an ungated call of the step may have been run by the application, and that is
  what the model reads;
- the write of the outcomes is fenced by the run's lease: a holder whose lease
  was taken writes none;
- ToolApproved fires for the calls that run, ToolDenied for the others.
"""

from __future__ import annotations

import copy
import tempfile
from typing import Any

import pytest
from test_repeated_call_ids_in_a_step import approved_calls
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

MAY_HAVE_RUN = "Tool call has no stored result, it may have run"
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
        for approval, approved in decisions.items():
            if approved is not None:
                record_approval(self.session(), approval, approved, None if approved else "no")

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


def _expected(tool: str, decision: bool | None) -> str:
    if decision is None:
        return NO_RESPONSE
    return f"{tool}:" if decision else "no"


def _each_follows_its_own_decision(world: World, decisions: dict[str, bool | None]) -> None:
    tools = {"a1": "x", "a2": "y"}
    world.park()
    world.decide(decisions)
    approved = [tools[each] for each, decision in decisions.items() if decision]
    assert approved_calls(world.session()) == [(tool, {}) for tool in approved]

    for turn in (1, 2):
        response = world.runtime().send(world.session(), "")

        assert world.counts == dict.fromkeys(approved, 1)
        assert world.outcomes() == {
            "c1": [_expected("x", decisions["a1"])],
            "c2": [_expected("y", decisions["a2"])],
        }
        assert response.pending_approvals == []
        assert len(world.requests) == turn  # moved on: one model step


@pytest.mark.parametrize("mix", list(MIXES))
def test_a_denial_closes_the_step_and_only_an_approved_call_runs(mix: str) -> None:
    _each_follows_its_own_decision(World(), MIXES[mix])


def test_an_ungated_open_call_may_have_run_and_the_others_get_their_outcome_in_one_write() -> None:
    world = World()
    world.park(ungated=True)
    world.decide({"a1": False, "a2": True})
    assert approved_calls(world.session()) == [("y", {})]
    before = len(world.document()["messages"])

    world.runtime().send(world.session(), "")

    assert world.counts == {"y": 1}
    assert world.outcomes() == {"c1": ["no"], "c2": ["y:"]}
    told = {
        entry["tool_call_id"]: entry["result"]
        for row in world.requests[-1].messages
        for entry in row.get("tool_results") or []
    }
    assert told == {"c1": "no", "c2": "y:", "c3": MAY_HAVE_RUN}
    rows = [entry["message"] for entry in world.document()["messages"][before:]]
    answering = [row for row in rows if row.get("type") == "tool_result"]
    # The start of the approved call, then one write with every outcome.
    assert [len(row["tool_results"]) for row in answering] == [0, 2]

    world.runtime().send(world.session(), "")
    assert world.counts == {"y": 1}
    assert world.outcomes() == {"c1": ["no"], "c2": ["y:"]}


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
def test_a_step_with_no_denial_runs_its_approved_calls_only(
    decisions: dict[str, bool | None],
) -> None:
    _each_follows_its_own_decision(World(), decisions)


def test_a_holder_whose_lease_was_taken_writes_no_outcome() -> None:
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
    # The approved call ran before that write. Its start is stored, and no outcome is.
    assert approved_calls(world.session()) == [("y", {})]
    assert world.counts == {"y": 1}
    assert world.document()["messages"][: len(before["messages"])] == before["messages"]
    [start] = world.document()["messages"][len(before["messages"]) :]
    assert start["message"]["harness_started"]["tool_call_id"] == "c2"
    assert world.outcomes() == {}
    assert world.requests == []


def test_the_events_name_each_call_by_its_own_decision() -> None:
    world = World()
    world.park()
    world.decide({"a1": False, "a2": True})

    world.runtime().send(world.session(), "")

    assert world.counts == {"y": 1}
    assert [getattr(event, "tool", "") for event in world.named("ToolApproved")] == ["y"]
    assert [getattr(event, "tool", "") for event in world.named("ToolDenied")] == ["x"]
