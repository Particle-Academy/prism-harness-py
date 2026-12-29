"""What decides a resumed call's offer is the park's own record, never the
resuming runtime's offer.

A paused step is resumed within what it recorded when it parked: its record
of the calls no source supplied (``harness_unsupplied``) and, on the
harness's own row, the tool names it offered. The resuming runtime's offer
can only narrow that, never grant. So a resume is REFUSED
``offer_probe_required``, with nothing written and nothing run, when its
record is there and cannot judge the step:

- it cannot be read (null, not a list, an entry that does not resolve);
- it contradicts the row's own recorded names (a call whose tool is outside
  them, not in the record).

A step with no record whose harness row carries valid names resumes within
those names (a tool outside them is answered not offered). A step with neither
says nothing about its tools, as an earlier version stored it: a person's yes to
its call carries the call out, once, also beside a new message. And whatever
runtime resumes (another one, no runtime registered), a call the park recorded
unsupplied never runs.
"""

from __future__ import annotations

import copy
import tempfile
from collections.abc import Callable
from typing import Any

import pytest
from test_repeated_call_ids_in_a_step import approved_calls
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)
from prism_harness.failures import harness_code

NOT_OFFERED = "Tool call was not run because its tool is not offered"
RESUME_REFUSED = (
    "This run may not resume (offer_probe_required): the step it resumes has no offer "
    "record the harness can verify, so none of its calls may run."
)
MODES = ModeRegistry(
    {"default": "m", "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["x"]}}}
)


def _runtime(counts: dict[str, int], *names: str, parks: bool = False) -> AgentRuntime:
    replies = (
        [LlmResponse(text="", finish_reason="tool_calls", tool_calls=[LlmToolCall("c1", "x", {})])]
        if parks
        else []
    )
    tools = ToolRegistry()
    for name in names:
        tools.register(CountingTool(name, counts))

    def client(request: LlmRequest) -> LlmResponse:
        return replies.pop(0) if replies else LlmResponse(text="ok", finish_reason="stop")

    return AgentRuntime(client=client, modes=MODES, tools=tools)


class World:
    def __init__(self, registered: AgentRuntime | None) -> None:
        directory = tempfile.mkdtemp(prefix="prism-offer-authority-")
        self.harness = PrismHarness(
            drivers={"f": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "f", "durable": "f"},
            runtime=registered,
        )

    def session(self) -> Any:
        return (
            self.harness.for_(Participant("User", 1))
            .session("p")
            .using_mode("m")
            .using_provider("openai")
            .using_model("x")
        )

    def document(self) -> Any:
        thread = self.session().thread()
        return copy.deepcopy(thread._store.get(thread._key))

    def edit(self, change: Callable[[dict[str, Any]], None]) -> None:
        """A direct store edit of the parked step's row."""
        thread = self.session().thread()
        document = self.document()
        for entry in document["messages"]:
            if entry["message"].get("tool_approval_requests"):
                change(entry["message"])
        thread._store.put(thread._key, document)

    def outcomes(self) -> dict[Any, list[str]]:
        found: dict[Any, list[str]] = {}
        for row in self.session().thread().rows():
            if row.get("type") == "tool_result":
                for entry in row.get("tool_results", []):
                    found.setdefault(entry["tool_call_id"], []).append(entry["result"])
        return found


def _parked_by_the_runtime(counts: dict[str, int]) -> tuple[World, list[str]]:
    """R1, registered, does not supply x; the model calls x; the run parks."""
    r1 = _runtime(counts, "free", parks=True)
    world = World(r1)
    response = r1.send(world.session(), "go")
    assert response.finish_reason == "awaiting_approval"
    approvals = [pending.id for pending in response.pending_approvals]
    return world, approvals


def _parked_by_a_host(counts: dict[str, int]) -> tuple[World, list[str]]:
    runtime = _runtime(counts, "free")
    world = World(runtime)
    world.session().thread().record(
        [
            {"type": "user", "content": "go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "x", "arguments": {}}],
                "tool_approval_requests": [
                    {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1}
                ],
            },
        ]
    )
    return world, ["a1"]


def _refused_resume(world: World, counts: dict[str, int], approvals: list[str]) -> None:
    for approval in approvals:
        record_approval(world.session(), approval, True)
    before = world.document()
    with pytest.raises(HarnessError) as error:
        _runtime(counts, "free", "x").send(world.session(), "")
    assert harness_code(error.value) == "offer_probe_required"
    assert str(error.value) == RESUME_REFUSED
    assert world.document()["messages"] == before["messages"]
    assert counts.get("x", 0) == 0


def _carried_out(
    world: World, counts: dict[str, int], approvals: list[str], prompt: str = ""
) -> None:
    for approval in approvals:
        record_approval(world.session(), approval, True)
    assert approved_calls(world.session()) == [("x", {})]
    _runtime(counts, "free", "x").send(world.session(), prompt)
    assert counts.get("x", 0) == 1
    assert world.outcomes()["c1"] == ["x:"]
    _runtime(counts, "free", "x").send(world.session(), "")
    assert counts.get("x", 0) == 1
    assert world.outcomes()["c1"] == ["x:"]


def _drop_record(row: dict[str, Any]) -> None:
    row.pop("harness_unsupplied", None)


def _drop_record_and_names(row: dict[str, Any]) -> None:
    row.pop("harness_unsupplied", None)
    row.pop("harness_tool_names", None)


EDITS: dict[str, Callable[[dict[str, Any]], None]] = {
    "record-null": lambda row: row.update(harness_unsupplied=None),
    "record-text": lambda row: row.update(harness_unsupplied="junk"),
    "record-entry-names-no-call": lambda row: row.update(
        harness_unsupplied=[{"tool_call_id": "nope", "approval_id": None}]
    ),
    "record-entry-no-approval-key": lambda row: row.update(
        harness_unsupplied=[{"tool_call_id": "c1"}]
    ),
    # The row's own names lack x, so x must be in the record.
    "record-emptied": lambda row: row.update(harness_unsupplied=[]),
}


@pytest.mark.parametrize("edit", list(EDITS))
def test_a_runtime_park_whose_record_cannot_judge_it_refuses_the_resume(edit: str) -> None:
    counts: dict[str, int] = {}
    world, approvals = _parked_by_the_runtime(counts)
    world.edit(EDITS[edit])
    _refused_resume(world, counts, approvals)


def test_a_runtime_park_with_neither_record_nor_names_is_carried_out_once_approved() -> None:
    counts: dict[str, int] = {}
    world, approvals = _parked_by_the_runtime(counts)
    world.edit(_drop_record_and_names)
    _carried_out(world, counts, approvals)


@pytest.mark.parametrize("edit", ["record-null", "record-text"])
def test_a_host_park_whose_record_cannot_judge_it_refuses_the_resume(edit: str) -> None:
    counts: dict[str, int] = {}
    world, approvals = _parked_by_a_host(counts)
    world.edit(EDITS[edit])
    _refused_resume(world, counts, approvals)


def test_a_host_park_with_no_record_is_carried_out_once_approved() -> None:
    counts: dict[str, int] = {}
    world, approvals = _parked_by_a_host(counts)
    world.edit(_drop_record)
    _carried_out(world, counts, approvals)


def test_a_new_message_beside_the_yes_carries_the_call_of_a_step_with_no_record_out() -> None:
    counts: dict[str, int] = {}
    world, approvals = _parked_by_a_host(counts)
    world.edit(_drop_record)
    _carried_out(world, counts, approvals, "something else")


def test_a_runtime_park_with_no_record_resumes_within_its_recorded_names() -> None:
    counts: dict[str, int] = {}
    world, approvals = _parked_by_the_runtime(counts)
    world.edit(_drop_record)
    for approval in approvals:
        record_approval(world.session(), approval, True)
    _runtime(counts, "free", "x").send(world.session(), "")
    assert counts.get("x", 0) == 0
    assert world.outcomes()["c1"] == ["Not run: x is not available to this run."]


def test_another_runtime_resuming_with_none_registered_never_runs_what_the_park_lacked() -> None:
    counts: dict[str, int] = {}
    world = World(None)
    r1 = _runtime(counts, "free", parks=True)
    response = r1.send(world.session(), "go")
    for pending in response.pending_approvals:
        record_approval(world.session(), pending.id, True)
    _runtime(counts, "free", "x").send(world.session(), "")
    assert counts.get("x", 0) == 0
    assert world.outcomes()["c1"] == [NOT_OFFERED]


def test_control_a_runtimes_own_park_with_x_offered_runs_once() -> None:
    counts: dict[str, int] = {}
    world = World(None)
    r2 = _runtime(counts, "free", "x", parks=True)
    response = r2.send(world.session(), "go")
    for pending in response.pending_approvals:
        record_approval(world.session(), pending.id, True)
    r2.send(world.session(), "")
    assert counts.get("x") == 1
