"""A resume acts on the step it reads under the lock.

A resume reads the thread once without the session lock, then takes the lock to
answer the paused step. Another writer can record a new step in between:

- the step read under the lock is the one that is answered, by its own decisions
  and its own record of the calls no source supplied;
- only a tool offered to both steps can run;
- no call runs without a person's yes to exactly that call, and none twice.

A singular decision row's approval id is held to the same exact-``str`` rule as
its siblings.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_r18_exact_str_ids import BAD
from test_r18_legacy_deny_only import World
from test_repeated_call_ids_in_a_step import approved_calls

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    Participant,
    PrismHarness,
    Session,
    record_approval,
)
from prism_harness.failures import harness_code


def _host_session(world: World) -> Any:
    """The same thread, reached by a host with no agent runtime: its parked
    step carries no record of the calls no source supplied."""
    thread = world.session().thread()
    directory = thread._store.directory
    host = PrismHarness(
        drivers={"f": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "f", "durable": "f"},
    )
    return (
        host.for_(Participant("User", 1))
        .session("p")
        .using_mode("m")
        .using_provider("openai")
        .using_model("x")
    )


def _new_step(session: Any, approved: bool, *, denied_sibling: bool = False) -> None:
    """Step B: gated call c9 (x), decided ``approved``; with
    ``denied_sibling``, also gated call c8 (y), denied."""
    calls = [{"id": "c9", "name": "x", "arguments": {}}]
    requests = [{"approval_id": "a9", "tool_call_id": "c9", "arguments_format": 1}]
    if denied_sibling:
        calls.append({"id": "c8", "name": "y", "arguments": {}})
        requests.append({"approval_id": "a8", "tool_call_id": "c8", "arguments_format": 1})
    session.thread().record(
        [
            {"type": "user", "content": "again"},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": calls,
                "tool_approval_requests": requests,
            },
        ]
    )
    record_approval(session, "a9", approved, None if approved else "no")
    if denied_sibling:
        record_approval(session, "a8", False, "no")


def _parked(world: World, *, record: bool) -> None:
    """Step A: one gated call x, parked through a harness WITH a runtime (it
    carries the record of the calls no source supplied) or, without ``record``,
    by an earlier version."""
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
    if not record:
        thread = world.session().thread()
        document = world.document()
        for entry in document["messages"]:
            entry["message"].pop("harness_unsupplied", None)
        thread._store.put(thread._key, document)


def _resume_with_a_write_before_the_lock(
    world: World, monkeypatch: pytest.MonkeyPatch, write: Any
) -> None:
    real = AgentRuntime._resolve_approvals
    after: list[bool] = []

    def racing(self: AgentRuntime, *args: Any, **kwargs: Any) -> Any:
        if not after:
            after.append(True)
            write()
        return real(self, *args, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_resolve_approvals", racing)
    world.runtime().send(world.session(), "")
    assert after, "the interleaving never happened"


def test_an_approved_step_stored_before_the_lock_runs_no_tool_the_turn_did_not_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Read without the lock: step A, denied. Before the lock: a host with no
    # runtime parks step B, for the same tool, and a person approves it. The turn was
    # not offered that tool.
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", False, "no")

    _resume_with_a_write_before_the_lock(
        world, monkeypatch, lambda: _new_step(_host_session(world), True)
    )
    assert approved_calls(world.session()) == [("x", {})]
    assert world.counts == {}
    assert world.outcomes()["c9"] == ["Not run: x is not available to this run."]

    world.runtime().send(world.session(), "")
    assert world.counts == {}
    assert world.outcomes()["c9"] == ["Not run: x is not available to this run."]


def test_a_step_stored_before_the_lock_runs_no_denied_call_and_none_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Read without the lock: step A, with no record, denied. Before the lock:
    # step B, one call approved and one denied.
    world = World()
    _parked(world, record=False)
    record_approval(world.session(), "a1", False, "no")

    _resume_with_a_write_before_the_lock(
        world, monkeypatch, lambda: _new_step(world.session(), True, denied_sibling=True)
    )
    assert approved_calls(world.session()) == [("x", {})]
    assert world.counts in ({}, {"x": 1})

    for _ in range(2):
        world.runtime().send(world.session(), "")
        assert world.counts in ({}, {"x": 1})
        assert world.outcomes()["c8"] == ["no"]
        assert len(world.outcomes()["c9"]) == 1


def test_without_an_interleaving_write_the_judged_step_is_answered() -> None:
    # The binding refuses only a changed step: the same resume with nothing
    # written in between answers step A.
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", True)

    world.runtime().send(world.session(), "")

    assert world.counts == {"x": 1}
    assert len(world.named("ToolApproved")) == 1


def _send(world: World, prompt: str = "") -> str | None:
    try:
        world.runtime().send(world.session(), prompt)
    except HarnessError as failure:
        return harness_code(failure)
    return None


def _host_step_b(session: Any, *, user: bool = True) -> None:
    """Step B as a host writes it in one record: its call c9, its request
    and an approval of it, as raw rows."""
    rows: list[dict[str, Any]] = [{"type": "user", "content": "again"}] if user else []
    rows.append(
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [{"id": "c9", "name": "x", "arguments": {}}],
            "tool_approval_requests": [
                {"approval_id": "a9", "tool_call_id": "c9", "arguments_format": 1}
            ],
        }
    )
    rows.append(
        {
            "type": "tool_result",
            "tool_results": [],
            "tool_approval_responses": [{"approval_id": "a9", "approved": True, "reason": None}],
        }
    )
    session.thread().record(rows)


def _when_the_resolver_waits_for_the_lock(
    monkeypatch: pytest.MonkeyPatch, write: Any
) -> list[bool]:
    """Run ``write`` once, inside the resolver, after its own unlocked read
    and before it takes the session lock."""
    real_lock, real_resolve = Session.lock, AgentRuntime._resolve_approvals
    inside: list[bool] = []
    fired: list[bool] = []

    def resolve(self: AgentRuntime, *args: Any, **kwargs: Any) -> Any:
        inside.append(True)
        try:
            return real_resolve(self, *args, **kwargs)
        finally:
            inside.pop()

    def lock(self: Session, callback: Any, *args: Any, **kwargs: Any) -> Any:
        if inside and not fired:
            fired.append(True)
            write()
        return real_lock(self, callback, *args, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_resolve_approvals", resolve)
    monkeypatch.setattr(Session, "lock", lock)
    return fired


def _before_the_call_starts(monkeypatch: pytest.MonkeyPatch, write: Any) -> list[bool]:
    """Run ``write`` once, after the locked read and before the approved
    call's started row is written."""
    real = AgentRuntime._start_call
    fired: list[bool] = []

    def start(*args: Any, **kwargs: Any) -> Any:
        if not fired:
            fired.append(True)
            write()
        return real(*args, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_start_call", staticmethod(start))
    return fired


@pytest.mark.parametrize("user", [True, False])
def test_a_host_step_parked_while_the_resolver_waits_for_the_lock_never_runs(
    monkeypatch: pytest.MonkeyPatch, user: bool
) -> None:
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", True)
    fired = _when_the_resolver_waits_for_the_lock(
        monkeypatch, lambda: _host_step_b(_host_session(world), user=user)
    )

    # The approval of step B is a row the application stored itself, for a step it
    # stored too: such a row runs nothing. The yes to step A came to a replaced call.
    for _ in range(2):
        _send(world)
        assert fired
        assert world.counts == {}
    assert world.named("ToolApproved") == []


def test_an_undecided_step_parked_while_the_resolver_waits_runs_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The waiting resume answers the step it reads under the lock: nobody had
    # decided anything about it.
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", True)

    def park_b() -> None:
        world.session().thread().record(
            [
                {"type": "user", "content": "again"},
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c9", "name": "x", "arguments": {}}],
                    "tool_approval_requests": [
                        {"approval_id": "a9", "tool_call_id": "c9", "arguments_format": 1}
                    ],
                },
            ]
        )

    fired = _when_the_resolver_waits_for_the_lock(monkeypatch, park_b)

    for _ in range(2):
        assert _send(world) is None
        assert fired
        assert world.counts == {}
        assert world.outcomes()["c9"] == ["No approval response provided"]


def test_a_resume_that_finds_its_step_already_answered_is_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Another worker's resume of the same step finished while this one
    # waited: nothing is left to answer, and nothing runs twice.
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", True)
    thread = world.session().thread()
    before = world.document()
    assert _send(world) is None
    assert world.counts == {"x": 1}
    after = world.document()
    thread._store.put(thread._key, before)
    world.counts.clear()
    fired = _when_the_resolver_waits_for_the_lock(
        monkeypatch, lambda: thread._store.put(thread._key, after)
    )

    code = _send(world)

    assert fired
    assert code is None
    assert world.counts == {}


@pytest.mark.parametrize("user", [True, False])
def test_a_host_step_written_before_the_approved_call_starts_never_runs(
    monkeypatch: pytest.MonkeyPatch, user: bool
) -> None:
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", True)
    fired = _before_the_call_starts(
        monkeypatch, lambda: _host_step_b(_host_session(world), user=user)
    )

    _send(world)

    assert fired
    assert world.counts == {}
    assert "c9" not in world.outcomes()


def test_a_new_message_never_runs_a_host_step_parked_before_its_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", True)
    real = AgentRuntime._resolve_approvals
    fired: list[bool] = []

    def resolve(self: AgentRuntime, *args: Any, **kwargs: Any) -> Any:
        if not fired:
            fired.append(True)
            _host_step_b(_host_session(world), user=False)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_resolve_approvals", resolve)

    _send(world, "hello")

    assert fired
    assert world.counts == {}


def _decision_row(value: Any) -> dict[str, Any]:
    return {"type": "tool_approval_response", "approval_id": value, "approved": True}


def _nested_decision(value: Any) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_response": {"approval_id": value, "approved": True, "reason": None},
    }


def _request_row_approval_id(value: Any) -> dict[str, Any]:
    return {
        "type": "tool_approval_request",
        "approvals": [{"approval_id": value, "tool_call_id": "c1"}],
    }


def _request_row_call_id(value: Any) -> dict[str, Any]:
    return {
        "type": "tool_approval_request",
        "approvals": [{"approval_id": "a1", "tool_call_id": value}],
    }


SHAPES = {
    "decision row": _decision_row,
    "nested decision": _nested_decision,
    "request row approval id": _request_row_approval_id,
    "request row call id": _request_row_call_id,
}


@pytest.mark.parametrize("bad", ["str-subclass", "str-subclass-lying"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_decision_or_request_row_id_must_be_an_exact_str(shape: str, bad: str) -> None:
    # Each row shape a reader takes a decision or a request from: a str
    # subclass is refused before it is flattened to its stored form, with
    # nothing written and nothing run.
    world = World()
    _parked(world, record=True)
    before = world.document()

    with pytest.raises(HarnessError) as refused:
        world.session().thread().record([SHAPES[shape](BAD[bad])])

    assert harness_code(refused.value) == "inconsistent_host_value"
    assert world.document() == before
    assert world.counts == {}
