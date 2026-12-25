"""A decision applies only to the call it was recorded for.

A later step whose approval request carries an approval id an earlier step
already asked for (and a person already decided) is a NEW request: the old
decision never authorizes its call. The reused id counts as NO decision for
it, so it is treated as any undecided gated call: the step the harness writes
parks, and a resume answers the call "No approval response provided", never
running it. The step is never closed as replaced, and no resume continues past
it while its call has no outcome.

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

from prism_harness import (
    AgentResponse,
    HarnessError,
    LlmResponse,
    Participant,
    Session,
    record_approval,
)
from prism_harness import runtime as runtime_module
from prism_harness.thread_rows import pending_approval_ids

REUSED = "apr_1"
REPLACED = "Tool call was not run because a later step replaced it"
NO_DECISION = "No approval response provided"
SCHEMA: dict[str, Any] = {
    "name": "answer",
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}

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
def test_a_harness_step_reusing_a_decided_id_is_undecided_and_never_runs(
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
    # Parked, as a step with an undecided gated call is; nothing under the
    # reused id can be decided.
    assert second.finish_reason == "awaiting_approval"
    assert second.pending_approvals == []
    assert second.decided_awaiting_resume is False

    again = resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == [NO_DECISION]
    assert again.finish_reason == "stop"
    resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == [NO_DECISION]


@pytest.mark.parametrize("mode", ["guarded", "chat"])
@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
@pytest.mark.parametrize(("call_id", "n"), LATER, ids=LATER_IDS)
@pytest.mark.parametrize("when", ["after_step_1_settled", "before_step_1_settled"])
def test_a_host_step_reusing_a_decided_id_is_undecided_and_never_runs(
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
    assert pending_approval_ids(rows(world.root())) == []
    first = resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == [NO_DECISION]
    assert first.finish_reason == "stop"

    resume(world)
    assert not ran(world, n)
    assert outcomes(world, n) == [NO_DECISION]


def later_world(approved: bool) -> Probe:
    """Step 1 asked under ``apr_1`` and was decided and settled; a host then
    recorded step 2 asking again under ``apr_1`` for another call."""
    world = Probe("guarded")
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
    resume(world)
    host_step(world, "c2", 2)
    return world


@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
@pytest.mark.parametrize("decision", [True, False], ids=["approve-again", "deny-again"])
def test_no_decision_can_be_recorded_under_the_reused_id_for_the_later_call(
    approved: bool, decision: bool
) -> None:
    world = later_world(approved)
    assert pending_approval_ids(rows(world.root())) == []
    with pytest.raises(HarnessError) as caught:
        record_approval(world.fresh().root(), REUSED, decision)
    assert caught.value.code == "approval_not_pending"

    resumed = resume(world)
    assert resumed.finish_reason == "stop"
    assert not ran(world, 2)
    assert outcomes(world, 2) == [NO_DECISION]


def test_a_new_message_supersedes_the_later_step_and_its_call_never_runs() -> None:
    world = later_world(True)
    world.text("Fresh.")
    answer = world.fresh().runtime.send(world.root(), "Something else")

    assert answer.finish_reason == "stop"
    assert not ran(world, 2)
    assert outcomes(world, 2) == [REPLACED]
    assert pending_approval_ids(rows(world.root())) == []


def test_a_structured_resume_answers_the_later_call_undecided() -> None:
    world = later_world(True)
    world.queue.append(LlmResponse(text="", finish_reason="stop", structured={"ok": True}))
    world.fresh().runtime.send_structured(world.root(), "", SCHEMA)
    assert not ran(world, 2)
    assert outcomes(world, 2) == [NO_DECISION]


def test_a_fresh_request_beside_a_reused_one_is_decided_and_the_reused_call_is_not() -> None:
    world = Probe("guarded")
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
    record_approval(world.fresh().root(), REUSED, True)
    resume(world)
    world.fresh().root().thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c2", "name": "echo", "arguments": {"n": 2}},
                    {"id": "c3", "name": "echo", "arguments": {"n": 3}},
                ],
                "tool_approval_requests": [
                    {"approval_id": REUSED, "tool_call_id": "c2"},
                    {"approval_id": "apr_2", "tool_call_id": "c3"},
                ],
            }
        ]
    )
    assert pending_approval_ids(rows(world.root())) == ["apr_2"]
    record_approval(world.fresh().root(), "apr_2", True)
    waiting = resume(world)

    assert ran(world, 3)
    assert not ran(world, 2)
    assert outcomes(world, 2) == [NO_DECISION]
    assert waiting.finish_reason == "stop"


def test_an_exact_copy_under_the_reused_id_asks_for_nothing() -> None:
    """A copy of step 1 (the same call under the same request) is no new
    step: it asks for nothing, and the session does not wait on it."""
    world = Probe("guarded")
    step = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "name": "echo", "arguments": {"n": 1}}],
        "tool_approval_requests": [{"approval_id": REUSED, "tool_call_id": "c1"}],
    }
    world.root().thread().record([{"type": "user", "content": "Go"}, step])
    record_approval(world.fresh().root(), REUSED, True)
    resume(world)
    world.fresh().root().thread().record([step])

    done = resume(world)
    assert done.finish_reason != "awaiting_approval"
    assert world.ran_with == [("echo", {"n": 1})]
