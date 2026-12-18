"""A decision applies only to the call it was recorded for.

A later step whose approval request carries an approval id an earlier step
already asked for (and a person already decided) is a NEW request: the old
decision never authorizes its call. Its call never runs on that decision; the
step stays unanswered and waits for its own decision.

Both writers are covered: the harness writing the later step (an id generator
that repeats) and a host recording it with ``Thread.record``; a mode that
gates the tool and one that does not; and an approval as well as a denial
decided for the earlier step. Every test enters at the public seam (``send``,
``record_approval``, ``Thread.record``); the model is scripted and the network
is refused.
"""

from __future__ import annotations

import socket
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from test_repeated_call_ids import Recording, rows, say

from prism_harness import AgentResponse, Participant, Session, record_approval
from prism_harness import runtime as runtime_module

REUSED = "apr_1"

GUARDED: dict[str, Any] = {
    "system_prompt": "Careful.",
    "tools": ["echo", "lookup"],
    "requires_approval": ["echo"],
    "max_steps": 8,
}
CHAT: dict[str, Any] = {"system_prompt": "Chat.", "tools": ["echo", "lookup"], "max_steps": 8}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


class _RepeatingId:
    """A uuid whose hex is always ``1``: every approval id the harness issues
    is ``apr_1``. A run id still comes out unique."""

    hex = "1"

    def __init__(self) -> None:
        self._text = str(uuid.uuid4())

    def __str__(self) -> str:
        return self._text


@pytest.fixture
def repeating_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_module, "uuid", SimpleNamespace(uuid4=_RepeatingId))


class Probe(Recording):
    def __init__(self, mode: str) -> None:
        self.mode = mode
        super().__init__()

    def _runtime(self) -> Any:
        runtime = super()._runtime()
        runtime._modes.register("guarded", GUARDED).register("chat", CHAT)
        return runtime

    def root(self) -> Session:
        session = self.harness.for_(Participant("User", "ada")).session("support")
        session.using_mode(self.mode)
        return session


def outcomes(world: Probe, n: int) -> list[str]:
    return [
        entry["result"]
        for row in rows(world.root())
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results") or []
        if (entry.get("args") or {}).get("n") == n
    ]


def ran(world: Probe, n: int) -> bool:
    return ("echo", {"n": n}) in world.ran_with


def resume(world: Probe) -> AgentResponse:
    world.text("Done.")
    return world.fresh().runtime.send(world.root(), "")


def host_step(world: Probe, call_id: str, n: int) -> None:
    world.fresh().root().thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": call_id, "name": "echo", "arguments": {"n": n}}],
                "tool_approval_requests": [{"approval_id": REUSED, "tool_call_id": call_id}],
            }
        ]
    )


LATER = [("c2", 2), ("c1", 2)]
LATER_IDS = ["other-call", "same-id-other-args"]


@pytest.mark.usefixtures("repeating_ids")
@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
@pytest.mark.parametrize(("call_id", "n"), LATER, ids=LATER_IDS)
def test_a_harness_step_reusing_a_decided_id_parks_and_never_runs(
    approved: bool, call_id: str, n: int
) -> None:
    world = Probe("guarded")
    session = world.root()
    say(world, ("c1", "echo", {"n": 1}))
    parked = world.runtime.send(session, "Go")
    assert [pending.id for pending in parked.pending_approvals] == [REUSED]
    record_approval(world.fresh().root(), REUSED, approved, None if approved else "no")

    # The resume settles step 1, then the model asks for a NEW call: the
    # harness issues its request under the same id.
    say(world, (call_id, "echo", {"n": n}))
    world.text("Done.")
    second = world.fresh().runtime.send(world.root(), "")

    assert ran(world, 1) is approved
    assert not ran(world, n)
    assert outcomes(world, n) == []
    assert second.finish_reason == "awaiting_approval"

    again = resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == []
    assert again.finish_reason == "awaiting_approval"


@pytest.mark.parametrize("mode", ["guarded", "chat"])
@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
@pytest.mark.parametrize(("call_id", "n"), LATER, ids=LATER_IDS)
@pytest.mark.parametrize("when", ["after_step_1_settled", "before_step_1_settled"])
def test_a_host_step_reusing_a_decided_id_parks_and_never_runs(
    mode: str, approved: bool, call_id: str, n: int, when: str
) -> None:
    world = Probe(mode)
    world.root().thread().record(
        [
            {"type": "user", "content": "Go"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "echo", "arguments": {"n": 1}}],
                "tool_approval_requests": [{"approval_id": REUSED, "tool_call_id": "c1"}],
            },
        ]
    )
    record_approval(world.fresh().root(), REUSED, approved, None if approved else "no")
    if when == "after_step_1_settled":
        resume(world)
        assert ran(world, 1) is approved

    host_step(world, call_id, n)
    first = resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == []
    assert first.finish_reason == "awaiting_approval"

    again = resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == []
    assert again.finish_reason == "awaiting_approval"
