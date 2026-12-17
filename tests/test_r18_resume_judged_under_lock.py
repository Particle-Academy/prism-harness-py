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
from test_r18_exact_str_ids import World as IdsWorld
from test_r18_legacy_deny_only import World

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    HarnessError,
    Participant,
    PrismHarness,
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
    # with no record, and approves it.
    world = World()
    _parked(world, record=True)
    record_approval(world.session(), "a1", False, "no")

    _resume_is_refused_with_nothing_written(
        world, monkeypatch, lambda: _new_step(_host_session(world), True)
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


@pytest.mark.parametrize("bad", ["str-subclass", "str-subclass-lying"])
def test_a_singular_decision_approval_id_must_be_an_exact_str(bad: str) -> None:
    # As its sibling fields: a str subclass is refused before it is
    # flattened to its stored form, with nothing written.
    world = IdsWorld()
    row = {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_response": {"approval_id": BAD[bad], "approved": True, "reason": None},
    }
    before = world.document()

    with pytest.raises(HarnessError) as refused:
        world.session().thread().record([row])

    assert harness_code(refused.value) == "inconsistent_host_value"
    assert world.document() == before
