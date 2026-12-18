"""An approval is recorded only while the offer its step was parked against
still holds the approved call's tool.

An approval made through ``AgentRuntime.decide`` or ``record_approval`` for a
call whose tool the session's offer no longer supplies is refused
``offer_probe_required`` when it is recorded: nothing is stored, the approval
stays pending, and no model is asked anything. ``record_approval`` on a
session with no offer to check against refuses an approval the same way. A
denial is always recorded, since it can only stop a call. And a resume still
runs no call whose tool is no longer offered, whatever decision is recorded
for it.

Entered as a host enters: the runtime parks a gated step through
``send(session, "go")``, the host decides, and the resume is
``send(session, "")``.
"""

from __future__ import annotations

import json
import tempfile
from typing import Any

import pytest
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
    Session,
    ToolAuthorizer,
    ToolRegistry,
    record_approval,
    tool_result_row,
)
from prism_harness.runtime import NOT_OFFERED_RESULT
from prism_harness.thread_rows import pending_approval_ids

MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {"m": {"tools": ["echo", "free"], "max_steps": 6, "requires_approval": ["echo"]}},
    }
)


class World:
    def __init__(self, registered: bool = True) -> None:
        directory = tempfile.mkdtemp(prefix="prism-offer-binding-")
        self.counts: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        #: Tools the offer no longer holds: changed through the authorizer,
        #: the public way an offer changes.
        self.withdrawn: set[str] = set()
        tools = ToolRegistry()
        for name in ("echo", "free"):
            tools.register(CountingTool(name, self.counts))

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            if len(self.requests) == 1:
                return LlmResponse(
                    text="",
                    finish_reason="tool_calls",
                    tool_calls=[LlmToolCall("c1", "echo", {"value": "a"})],
                )
            return LlmResponse(text="done", finish_reason="stop")

        self.runtime = AgentRuntime(
            client=client,
            modes=MODES,
            tools=tools,
            authorizer=ToolAuthorizer(
                enabled=True,
                offer=lambda _session, tool: tool.name not in self.withdrawn,
                call=lambda *_: True,
            ),
        )
        self.harness = PrismHarness(
            drivers={"f": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "f", "durable": "f"},
            runtime=self.runtime if registered else None,
        )

    def session(self) -> Session:
        return self.harness.for_(Participant("User", 1)).session("top").using_mode("m")

    def park(self) -> str:
        parked = self.runtime.send(self.session(), "go")
        assert parked.finish_reason == "awaiting_approval"
        assert len(parked.pending_approvals) == 1
        return parked.pending_approvals[0].id

    def stored(self) -> str:
        return json.dumps(
            [
                [m.position, m.message, m.run_id, m.recorded_at, m.written_by_harness]
                for m in self.session().thread().messages()
            ],
            sort_keys=True,
        )

    def pending(self) -> list[str]:
        return pending_approval_ids(self.session().thread().rows())

    def outcomes(self) -> list[str]:
        return [
            entry["result"]
            for m in self.session().thread().messages()
            if m.message.get("type") == "tool_result"
            for entry in m.message.get("tool_results") or []
        ]


def decide(world: World, how: str, approval_id: str, approved: bool) -> None:
    if how == "decide":
        world.runtime.decide(world.session(), approval_id, approved)
    else:
        record_approval(world.session(), approval_id, approved)


def code(error: HarnessError) -> str:
    return str(getattr(error.code, "value", error.code))


HOW = pytest.mark.parametrize("how", ["decide", "record_approval"])


@HOW
def test_an_approval_is_refused_when_the_offer_no_longer_holds_its_tool(how: str) -> None:
    world = World()
    approval = world.park()
    world.withdrawn.add("echo")
    before, asked = world.stored(), len(world.requests)

    with pytest.raises(HarnessError) as refused:
        decide(world, how, approval, True)

    assert code(refused.value) == "offer_probe_required"
    assert world.stored() == before
    assert world.pending() == [approval]
    assert len(world.requests) == asked
    assert world.counts == {}


@HOW
def test_a_denial_is_recorded_whatever_the_offer_holds_now(how: str) -> None:
    world = World()
    approval = world.park()
    world.withdrawn.add("echo")

    decide(world, how, approval, False)
    world.runtime.send(world.session(), "")

    assert world.pending() == []
    assert world.counts == {}


@HOW
def test_an_approval_is_recorded_and_runs_once_while_the_offer_holds_its_tool(how: str) -> None:
    world = World()
    approval = world.park()

    decide(world, how, approval, True)
    world.runtime.send(world.session(), "")

    assert world.counts == {"echo": 1}
    assert world.outcomes() == ["echo:a"]


def test_record_approval_refuses_an_approval_when_no_offer_can_be_checked() -> None:
    world = World(registered=False)
    approval = world.park()
    before, asked = world.stored(), len(world.requests)

    # A session handed out by a harness with no runtime registered, that no
    # runtime has served: nothing can say what its offer holds.
    with pytest.raises(HarnessError) as refused:
        record_approval(world.session(), approval, True)

    assert code(refused.value) == "offer_probe_required"
    assert world.stored() == before
    assert world.pending() == [approval]
    assert len(world.requests) == asked


def test_record_approval_records_a_denial_when_no_offer_can_be_checked() -> None:
    world = World(registered=False)
    approval = world.park()

    record_approval(world.session(), approval, False)

    assert world.pending() == []


def test_a_resume_runs_no_call_whose_tool_is_no_longer_offered_whatever_was_recorded() -> None:
    world = World()
    approval = world.park()
    world.withdrawn.add("echo")
    # A recorded approval, written as the harness writes its own decisions.
    decision: dict[str, Any] = {"approval_id": approval, "approved": True, "reason": None}
    world.session().thread()._record_decisions([tool_result_row([], [decision])], None)

    world.runtime.send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == [NOT_OFFERED_RESULT]
