"""A parked step that a later row replaced runs none of its gated calls.

A parked step is REPLACED by any later assistant row with tool calls, or by an
assistant text row or a user row recorded OUTSIDE the runs that own it (the run that
recorded it, and every run that recorded one of its results): no run id, or another
run. The next turn then stores ONE outcome for each of its calls with no result, "Tool
call was not run because a later step replaced it", on a row marked
``harness_replaced_step``; nothing of it runs. An answer given in between is taken and
starts nothing. The harness's own rows in the runs resolving it never replace it, and a
host that hands the step's own run id to the public ``Thread.record`` gains nothing.

A new message through the harness replaces nothing: it carries out the stored answers
first.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest
from test_repeated_call_ids_in_a_step import (
    Recording,
    approved_calls,
    park,
    rows,
    stored_messages,
    stored_park,
)

from prism_harness import HarnessError, Session, record_approval
from prism_harness.plans.thread_facts import approval_decisions
from prism_harness.resume_rows import (
    INTERRUPTED_RESULT,
    REPLACED_STEP,
    SUPERSEDED,
    SUPERSEDED_RESULT,
    pending_approval_ids,
    superseded_approval_ids,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


SUPERSEDING: dict[str, dict[str, Any]] = {
    "assistant_text": {
        "type": "assistant",
        "content": "An aside.",
        "tool_calls": [],
        "additional_content": {},
        "tool_approval_requests": [],
    },
    "assistant_step": {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "later",
                "name": "echo",
                "arguments": {"n": 7},
                "result_id": None,
                "reasoning_id": None,
                "reasoning_summary": None,
            }
        ],
        "additional_content": {},
        "tool_approval_requests": [],
    },
    "user": {"type": "user", "content": "Something else."},
}

STEPS = {
    "unique": (("a", "echo", {"n": 1}), ("b", "echo", {"n": 2}), ("c", "lookup", {"n": 3})),
    "repeated": (("dup", "echo", {"n": 1}), ("dup", "echo", {"n": 2})),
}


def parked_run_id(session: Session) -> str:
    for entry in reversed(session.thread().messages()):
        if entry.message.get("tool_approval_requests"):
            assert entry.run_id is not None
            return entry.run_id
    raise AssertionError("nothing parked")


def outcomes_of(session: Session, n: int) -> list[str]:
    return [
        entry["result"]
        for row in rows(session)
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry["args"].get("n") == n
    ]


def marks(session: Session) -> list[Any]:
    """The marks of every row that says a step was replaced."""
    return [
        row[mark] for row in rows(session) for mark in (SUPERSEDED, REPLACED_STEP) if mark in row
    ]


def parked_step(world: Recording, step: str) -> list[str]:
    """Two calls under one id: a step version 0.5.5 stored."""
    _, approvals = (stored_park if step == "repeated" else park)(world, *STEPS[step])
    return approvals


def nothing_of_it_runs(world: Recording, approvals: list[str]) -> None:
    """An answer between the row and the next turn is taken and starts nothing, and
    each call of the parked step has one outcome from the next turn on."""
    assert marks(world.root()) == []
    record_approval(world.fresh().root(), approvals[1], True)
    for text in ("Done.", "Again."):
        world.text(text)
        world.fresh().runtime.send(world.root(), "")
    assert not any(name == "echo" for name, _ in world.ran_with)
    assert outcomes_of(world.root(), 1) == [SUPERSEDED_RESULT]
    assert outcomes_of(world.root(), 2) == [SUPERSEDED_RESULT]
    assert marks(world.root()).count({"position": 2}) == 1
    stored = rows(world.root())
    assert superseded_approval_ids(stored) == set(approvals)
    assert approval_decisions(stored) == {}
    assert pending_approval_ids(stored) == []
    # The same yes once more says nothing new.
    before = stored_messages(world.root())
    for approval in approvals:
        record_approval(world.fresh().root(), approval, True)
    assert stored_messages(world.root()) == before


@pytest.mark.parametrize("step", sorted(STEPS))
@pytest.mark.parametrize("run", ["none", "another"])
@pytest.mark.parametrize("kind", sorted(SUPERSEDING))
def test_a_host_recorded_row_supersedes_the_parked_step(kind: str, run: str, step: str) -> None:
    world = Recording()
    approvals = parked_step(world, step)
    # A person approves the first call while the step is answerable.
    record_approval(world.fresh().root(), approvals[0], True)
    host = world.fresh().root()
    run_id = {"none": None, "another": "host-run"}[run]

    host.thread().record([dict(SUPERSEDING[kind])], run_id)

    assert pending_approval_ids(rows(world.fresh().root())) == []
    nothing_of_it_runs(world, approvals)


def test_the_harness_own_rows_in_its_run_do_not_supersede() -> None:
    """A resume answers the step and then writes its own text answer in its
    run: no denial, and the approved call ran once."""
    world = Recording()
    _, approvals = park(world, ("a", "echo", {"n": 1}))
    record_approval(world.fresh().root(), approvals[0], True)
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")

    assert world.ran_with == [("echo", {"n": 1})]
    assert marks(world.root()) == []


@pytest.mark.parametrize("step", sorted(STEPS))
@pytest.mark.parametrize("kind", ["assistant_text", "user"])
def test_a_host_row_carrying_the_steps_own_run_id_supersedes_it(kind: str, step: str) -> None:
    """A run id a CALLER passes is always outside, the step's own included:
    only the runtime's own in-run recording is inside. The host's row
    replaces the step: one outcome per open call, and nothing runs."""
    world = Recording()
    approvals = parked_step(world, step)
    record_approval(world.fresh().root(), approvals[0], True)
    host = world.fresh().root()

    host.thread().record([dict(SUPERSEDING[kind])], parked_run_id(host))

    nothing_of_it_runs(world, approvals)


@pytest.mark.parametrize("writer", ["runtime", "host"])
@pytest.mark.parametrize(("run", "owns"), [("r0", True), ("r1", True), ("r2", False)])
def test_the_runtime_own_row_is_inside_only_in_an_owning_run(
    run: str, owns: bool, writer: str
) -> None:
    """The runtime's own recording (the private _record_in_run) is inside
    when its run owns the step (it recorded the step, r0, or one of its
    results, r1). Only rows the HARNESS wrote make a run an owner: a step and a result a host recorded under those run ids make
    no run one, so the runtime's row supersedes."""
    from prism_harness.thread import _record_in_run

    world = Recording()
    session = _stored_step(world, [("apr_a", "a"), ("apr_b", "b")], "a", writer == "runtime")
    supersedes = not (owns and writer == "runtime")

    _record_in_run(session.thread(), [{"type": "user", "content": "Later."}], run)

    assert marks(world.root()) == []
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    assert world.ran_with == []
    if not supersedes:
        expected = "No approval response provided"
    else:
        # The application may have run a call of a step it recorded itself.
        expected = SUPERSEDED_RESULT if writer == "runtime" else INTERRUPTED_RESULT
    assert outcomes_of(world.root(), 2) == [expected]
    assert marks(world.root()) == ([{"position": 2}] if supersedes else [])


def test_a_later_step_with_tool_calls_supersedes_even_under_the_steps_own_run_id() -> None:
    world = Recording()
    _, approvals = park(world, ("a", "echo", {"n": 1}))
    root = world.fresh().root()

    root.thread().record([dict(SUPERSEDING["assistant_step"])], parked_run_id(root))

    assert marks(world.root()) == []
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    assert world.ran_with == []
    assert outcomes_of(world.root(), 1) == [SUPERSEDED_RESULT]
    assert superseded_approval_ids(rows(world.root())) == set(approvals)


def test_a_call_with_a_result_is_not_denied_again() -> None:
    world = Recording()
    _, approvals = park(world, ("a", "echo", {"n": 1}), ("b", "echo", {"n": 2}))
    record_approval(world.fresh().root(), approvals[0], True)
    record_approval(world.fresh().root(), approvals[1], False, "no")
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    world.fresh().root().thread().record([dict(SUPERSEDING["user"])])

    assert marks(world.root()) == []
    assert outcomes_of(world.root(), 1) == ["echo:1"]


@pytest.mark.parametrize("decided", [False, True], ids=["undecided", "approved"])
def test_a_new_message_carries_out_the_stored_yes_and_closes_the_parked_step(
    decided: bool,
) -> None:
    """A new message through the harness is a new run: a call a person approved is
    carried out first, once, and the call nobody decided is refused. Then the
    message is answered."""
    world = Recording()
    _, approvals = park(world, ("a", "echo", {"n": 1}), ("b", "echo", {"n": 2}))
    if decided:
        record_approval(world.fresh().root(), approvals[0], True)
    assert approved_calls(world.root()) == ([("echo", {"n": 1})] if decided else [])
    world.text("Answered.")

    world.fresh().runtime.send(world.root(), "Something else.")

    ran = [("echo", {"n": 1})] if decided else []
    assert world.ran_with == ran
    nobody = "No approval response provided"
    assert outcomes_of(world.root(), 1) == ["echo:1" if decided else nobody]
    assert outcomes_of(world.root(), 2) == [nobody]
    assert marks(world.root()) == []
    for approval in approvals[1:] if decided else approvals:
        with pytest.raises(HarnessError):
            record_approval(world.fresh().root(), approval, True)
    world.text("Again.")
    world.fresh().runtime.send(world.root(), "")
    assert world.ran_with == ran


# -- the release lines' rules (G-387 round 13) ----------------------------------------


def _stored_step(
    world: Recording, requests: list[tuple[str, str]], prior: str | None, runtime: bool = False
) -> Session:
    """A step as another writer left it: echo calls a (n=1) and b (n=2), the
    requests given, and (optionally) a result for one call recorded under the
    run ``r1``. ``runtime``: both written as the runtime writes its own rows
    (its private in-run write), else through the public ``record``."""
    from prism_harness.thread import _record_in_run
    from prism_harness.thread_rows import (
        ToolCallInput,
        assistant_row,
        tool_result_entry,
        tool_result_row,
    )

    session = world.root()
    calls = [ToolCallInput("a", "echo", {"n": 1}), ToolCallInput("b", "echo", {"n": 2})]
    step = assistant_row(
        "",
        calls,
        {},
        [
            {"approval_id": approval, "tool_call_id": call, "arguments_format": 1}
            for approval, call in requests
        ],
    )
    step["harness_tool_names"] = ["echo", "lookup"]
    if runtime:
        _record_in_run(session.thread(), [{"type": "user", "content": "go"}, step], "r0")
    else:
        session.thread().record([{"type": "user", "content": "go"}, step], "r0")
    if prior is not None:
        call = calls[0] if prior == "a" else calls[1]
        row = tool_result_row([tool_result_entry(call, "prior")])
        if runtime:
            _record_in_run(session.thread(), [row], "r1")
        else:
            session.thread().record([row], "r1")
    return session


@pytest.mark.parametrize("run", ["r0", "r1", "r2", None])
def test_a_host_text_or_user_row_supersedes_whatever_run_id_it_carries(run: str | None) -> None:
    """A run id a caller passes is outside, even an owning run's (the run
    that recorded the step, r0, or one of its results, r1)."""
    world = Recording()
    session = _stored_step(world, [("apr_a", "a"), ("apr_b", "b")], "a")

    session.thread().record([{"type": "user", "content": "Later."}], run)

    assert marks(world.root()) == []
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    assert not any(name == "echo" for name, _ in world.ran_with)
    assert outcomes_of(world.root(), 2) == [INTERRUPTED_RESULT]
    assert marks(world.root()) == [{"position": 2}]


def test_a_repeated_approval_id_across_distinct_calls_fails_closed() -> None:
    world = Recording()
    _stored_step(world, [("apr_same", "a"), ("apr_same", "b")], None)

    record_approval(world.fresh().root(), "apr_same", True)
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")

    assert world.ran_with == []
    # The application recorded the step, so it may have run its calls itself: that is
    # what the model reads, and nothing is stored for them.
    assert outcomes_of(world.root(), 1) == outcomes_of(world.root(), 2) == []
    sent = [e for m in world.requests[-1].messages for e in m.get("tool_results") or []]
    assert [e["result"] for e in sent] == [INTERRUPTED_RESULT] * 2
    decisions = [
        response
        for row in rows(world.root())
        if row.get("type") == "tool_result"
        for response in row.get("tool_approval_responses", [])
    ]
    # Stored as it was given, and an approval of neither call.
    assert decisions and all(response["approved"] is True for response in decisions)
    assert approval_decisions(rows(world.root())) == {"apr_same": False}


@pytest.mark.parametrize("how", ["record_approval", "decide"])
def test_a_second_decision_on_a_decided_approval_stays_refused(how: str) -> None:
    """G-401: an approval answered once is answered; a second answer, either
    way, is refused with nothing written, and only the first one counts."""
    world = Recording()
    _, approvals = park(world, ("a", "echo", {"n": 1}))
    record_approval(world.fresh().root(), approvals[0], False, "no")
    before = rows(world.fresh().root())

    with pytest.raises(HarnessError) as caught:
        if how == "record_approval":
            record_approval(world.fresh().root(), approvals[0], True)
        else:
            world.fresh().runtime.decide(world.root(), approvals[0], True)

    assert caught.value.code == "approval_not_pending"
    assert rows(world.fresh().root()) == before
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    assert world.ran_with == []
    assert outcomes_of(world.root(), 1) == ["no"]
