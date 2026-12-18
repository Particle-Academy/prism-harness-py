"""An approval of a step that can only be denied is refused when it is made.

A paused step with no offer record the harness can verify (a host's step, or
one an earlier version parked) never runs a call. An APPROVAL of one of its
calls is refused ``offer_probe_required`` at the decision itself, as the
reference refuses it, with nothing written: no decision row, and the stored
session byte for byte as it was. A denial is still recorded and closes the
step on resume.

Entered at the real seams: ``record_approval`` and ``AgentRuntime.decide``.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_runtime import CountingTool

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    LlmRequest,
    LlmResponse,
    ModeRegistry,
    Participant,
    PrismHarness,
    ToolRegistry,
    record_approval,
)
from prism_harness.failures import harness_code

OFFER_PROBE_REQUIRED = (
    "This run may not resume (offer_probe_required): the step it resumes has no "
    "offer record the harness can verify, so none of its calls may run."
)
NO_RESPONSE = "No approval response provided"
MODES = ModeRegistry(
    {
        "default": "m",
        "modes": {"m": {"tools": ["*"], "max_steps": 6, "requires_approval": ["x", "y"]}},
    }
)


class World:
    def __init__(self) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="prism-deny-only-decide-"))
        self.counts: dict[str, int] = {}
        self.requests: list[LlmRequest] = []
        directory = str(self.directory)
        self.harness = PrismHarness(
            drivers={"f": lambda: FileSessionStore(directory)},
            stores={"ephemeral": "f", "durable": "f"},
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
        for name in ("x", "y"):
            tools.register(CountingTool(name, self.counts))

        def client(request: LlmRequest) -> LlmResponse:
            self.requests.append(request)
            return LlmResponse(text="moved on", finish_reason="stop")

        return AgentRuntime(client=client, modes=MODES, tools=tools)

    def host_step(self, second_id: str = "c2") -> None:
        """A host's step: two gated calls, recorded with no offer record."""
        self.session().thread().record(
            [
                {"type": "user", "content": "go"},
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "name": "x", "arguments": {}},
                        {"id": second_id, "name": "y", "arguments": {}},
                    ],
                    "tool_approval_requests": [
                        {"approval_id": "a1", "tool_call_id": "c1", "arguments_format": 1},
                        {"approval_id": "a2", "tool_call_id": second_id, "arguments_format": 1},
                    ],
                },
            ]
        )

    def stored(self) -> dict[str, bytes]:
        """Every file the session's stores hold, byte for byte, but the
        session lock's own fence record, which every locked call leaves (a
        decision refused ``approval_not_pending`` leaves it the same). That
        record is left out only by its exact key, and it holds exactly one
        ``token`` string and nothing else."""
        lease = f"{self.session().key()}:lease"
        found: dict[str, bytes] = {}
        for root, _dirs, files in os.walk(self.directory):
            for name in files:
                path = Path(root) / name
                content = path.read_bytes()
                record = json.loads(content)
                if record.get("key") == lease:
                    payload = record.get("payload")
                    assert type(payload) is dict
                    assert list(payload) == ["token"]
                    assert type(payload["token"]) is str
                    continue
                found[str(path.relative_to(self.directory))] = content
        return found

    def decisions(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for row in self.session().thread().rows():
            found.extend(row.get("tool_approval_responses") or [])
        return found

    def outcomes(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for row in self.session().thread().rows():
            if row.get("type") == "tool_result":
                for entry in row.get("tool_results", []):
                    found.setdefault(entry["tool_call_id"], []).append(entry["result"])
        return found


def _through_record_approval(world: World, approval: str, approved: bool) -> None:
    record_approval(world.session(), approval, approved, None if approved else "no")


def _through_decide(world: World, approval: str, approved: bool) -> None:
    world.runtime().decide(world.session(), approval, approved, None if approved else "no")


ENTRIES: dict[str, Callable[[World, str, bool], None]] = {
    "record_approval": _through_record_approval,
    "decide": _through_decide,
}


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_an_approval_of_a_step_that_can_only_be_denied_is_refused_with_nothing_written(
    entry: str,
) -> None:
    world = World()
    world.host_step()
    before = world.stored()

    with pytest.raises(HarnessError) as refused:
        ENTRIES[entry](world, "a1", True)

    assert harness_code(refused.value) == "offer_probe_required"
    assert str(refused.value) == OFFER_PROBE_REQUIRED
    assert world.stored() == before
    assert world.decisions() == []
    assert world.counts == {}
    assert world.requests == []


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_an_approval_after_a_denial_of_the_same_step_is_refused_too(entry: str) -> None:
    world = World()
    world.host_step()
    ENTRIES[entry](world, "a1", False)
    before = world.stored()

    with pytest.raises(HarnessError) as refused:
        ENTRIES[entry](world, "a2", True)

    assert harness_code(refused.value) == "offer_probe_required"
    assert world.stored() == before
    assert [(row["approval_id"], row["approved"]) for row in world.decisions()] == [("a1", False)]


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_a_denial_is_recorded_and_the_resume_closes_the_step_with_nothing_run(
    entry: str,
) -> None:
    world = World()
    world.host_step()
    ENTRIES[entry](world, "a1", False)
    with pytest.raises(HarnessError):
        ENTRIES[entry](world, "a2", True)

    response = world.runtime().send(world.session(), "")

    assert world.counts == {}
    assert world.outcomes() == {"c1": ["no"], "c2": [NO_RESPONSE]}
    assert response.pending_approvals == []


def test_an_approval_of_a_step_whose_call_ids_repeat_is_recorded_as_a_denial() -> None:
    # The reference reads every decision on such a step as a denial first,
    # so nothing approved is left to refuse.
    world = World()
    world.host_step(second_id="c1")

    record_approval(world.session(), "a1", True)

    assert [(row["approval_id"], row["approved"]) for row in world.decisions()] == [("a1", False)]
    assert world.counts == {}
