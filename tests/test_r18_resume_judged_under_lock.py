"""A resume acts only on the step it judged, judged again under the lock.

A resume reads the thread once without the session lock to decide whether
the paused step can be approved or only denied, then takes the lock to
answer it. Anything another writer records in between must not let a call
run on a judgement made about different rows:

- the step answered under the lock must be the very step that was judged;
  when it is not, the resume is refused with nothing written and nothing
  run;
- the judgement itself (can only be denied, the recorded offer, the record
  of calls no source supplied) is made again from the rows read under the
  lock, and that is the one the answer acts on.

Both directions are pinned: a step that could be approved when read and
can only be denied under the lock, and the reverse. A singular decision
row's approval id is held to the same exact-``str`` rule as its siblings.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_r18_exact_str_ids import BAD
from test_r18_legacy_deny_only import World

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


def _new_step(
    session: Any, approved: bool, *, denied_sibling: bool = False, deny_only: bool = False
) -> None:
    """Step B: gated call c9 (x), decided ``approved``; with
    ``denied_sibling``, also gated call c8 (y), denied. With ``deny_only``
    (a step that can only be denied), the approval is refused when it is
    made, ``offer_probe_required``, and nothing is written."""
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
    if deny_only and approved:
        with pytest.raises(HarnessError) as refused:
            record_approval(session, "a9", True)
        assert harness_code(refused.value) == "offer_probe_required"
    else:
        record_approval(session, "a9", approved, None if approved else "no")
    if denied_sibling:
        record_approval(session, "a8", False, "no")


def _parked(world: World, *, record: bool) -> None:
    """Step A: one gated call x, parked through a harness WITH a runtime (it
    carries the record of the calls no source supplied, so it can be
    approved) or, without ``record``, by an earlier version (no record: it
    can only be denied)."""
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


def _resume_is_refused_with_nothing_written(
    world: World, monkeypatch: pytest.MonkeyPatch, write: Any
) -> None:
    real = AgentRuntime._resolve_approvals
    after: list[Any] = []

    def racing(self: AgentRuntime, *args: Any, **kwargs: Any) -> Any:
        if not after:
            write()
            after.append(world.document())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_resolve_approvals", racing)

    with pytest.raises(HarnessError) as refused:
        world.runtime().send(world.session(), "")

    assert after, "the interleaving never happened"
    assert harness_code(refused.value) == "offer_probe_required"
    assert world.counts == {}
    assert world.named("ToolApproved") == []
    assert world.document() == after[0]


def test_a_step_that_can_only_be_denied_once_the_lock_is_held_never_runs_an_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Read without the lock: step A, with its record, denied, so the resume
    # may answer it. Before the lock: a host with no runtime parks step B,
    # with no record, and tries to approve it (refused when it is made).
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", False, "no")

    _resume_is_refused_with_nothing_written(
        world, monkeypatch, lambda: _new_step(_host_session(world), True, deny_only=True)
    )
    assert "c9" not in world.outcomes()


def test_a_step_judged_deny_only_is_never_answered_as_a_different_step_under_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Read without the lock: step A, with no record, denied, so it can only
    # be denied. Before the lock: step B, parked with its record, one call
    # approved and one denied. The answer is for the step that was judged,
    # and B is not it: none of B's calls is closed on A's judgement.
    world = World()
    _parked(world, record=False)
    record_approval(world.session(), "a1", False, "no")

    _resume_is_refused_with_nothing_written(
        world, monkeypatch, lambda: _new_step(world.session(), True, denied_sibling=True)
    )
    assert "c9" not in world.outcomes()
    assert "c8" not in world.outcomes()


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

    code = _send(world)

    assert fired
    assert code == "offer_probe_required"
    assert world.counts == {}
    assert world.named("ToolApproved") == []


def test_an_undecided_step_parked_while_the_resolver_waits_is_left_for_its_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A waiting resume never closes a step it did not judge, before its
    # person has decided anything on it.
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

    code = _send(world)

    assert fired
    assert code == "offer_probe_required"
    assert world.counts == {}
    assert "c9" not in world.outcomes()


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
