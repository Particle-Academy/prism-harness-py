"""G-387 round 11, item 7 (extended in round 12): THE INVARIANT MATRIX.

Every child-state reader, through every phase of a runner start, read from
INSIDE the start's own run (the Session object that run uses), from OUTSIDE it
(a fresh Session over the same stores, a decision through ``record_approval``)
and from the start's OWN Session object used outside its run. The expected
values are written first, as symbols, from the rules of BRIEF-R7..R12; each
symbol is then resolved per scenario:

- ``P`` prior: what the reader returned before the start began.
- ``C`` committed: what the start's commit (b) wrote (its mode ``work``, its
  binding, refs, depth and ceiling, its run, its delegation count and hold).
- ``A`` absent: no binding, depth 0, no ceiling, no delegation count, while
  the session still reads as a child the runner started (provisional).
- ``K`` kept: the last CONFIRMED run tree and plan ledger (round 10), which
  for a child never started is a pair of nones.
- ``E`` ended: the call the start's task row ended reads ended, nothing is
  pending, no paused row, and a decision on it is refused
  ``approval_not_pending``.
- ``Y`` / ``N`` / ``0``: true, false, none.
- ``R`` refused: a turn on the child is refused ``child_binding_missing``.
- ``D`` denied: a second runner start onto the child is ``denied``, writes
  nothing at all (every stored record byte-identical) and makes no model
  request.
- ``B`` busy: the same while the start's own run holds the child, whatever a
  person had decided before it.

Phases: before the gate (read while the gate reads its facts); in a
``RunStarted`` listener for the start's run; after (b) (the start's window,
before its task row); during the start's own run (its first model call); in a
``ToolDenied`` listener for the call its task row ended (parked only); after the
task row (the run finished); in a ``RunFailed`` listener and after a failed
start whose undo landed; the same for a failed start whose undo failed too. For
the ``failed_*`` phases "inside" reads the Session object the run used, after
its run ended: its own view is cleared with the run. The ``failing_*`` phases
read DURING the failure, inside the failing run's ``RunFailed`` listener.

Round 13 adds the scenarios ``repeated`` (a child parked on two gated calls
sharing one id) and ``mixed`` (a gated call sharing its id with an UNGATED call
that already ran, approved by a person while answerable: "mixed repeated");
the readers ``mark`` (the RAW stored bytes of every ended mark on the child's
thread), ``decided`` (the decision standing for the approval) and ``ran``
(every tool the child ran); the action ``host_turn`` (a new message to the
child from a host); and the start outcomes that end AFTER the task row: a
read inside a ``RunFinished`` listener, a start that fails after its task row
(``failing_kept`` / ``failed_kept``), a store failure right after the task-row
write (``failing_write`` / ``failed_write``), a start whose context is
cancelled inside its run before its first model step (``cancelled``), and a
completed start followed by a host turn (``completes_plus``). ``H`` is a host
turn that is never refused as unbound (it runs, or is refused for the
delegation's spent ceiling); ``L`` the later run a host turn began.

PHP's ``cancel S`` column has no Python counterpart: there is no cancel by run
id (no durable tree cancel, G-285); a host cancels a start through the context
it handed the runner, which the ``cancelled`` outcome covers.

Round 14 (G-404) adds the action ``supersede``: a host's user row recorded on
the child's thread by ANOTHER worker (another OS thread, its own objects),
concurrently with the phase. ``S``: it records, and it adds no replaced
denial, because the start's task row already ended every call of the step.
And THE RESOLUTION MATRIX at the end of this file: a superseding row, a new
message or a decision, from the same worker (inside the approved tool) or
another, before, DURING and after the resolver runs an approved call. Every
gated call ends with exactly one outcome.

Every future fix must keep this green.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable, Iterator
from functools import cache
from typing import Any

import pytest
from test_run_starts import direct, stored
from test_run_starts_r8 import is_child
from test_run_starts_r9 import fail_the_undo, start
from test_step_allowance import World, rewrite_paused_row
from test_step_allowance_r2 import drop_child_field
from test_step_allowance_r6 import dead_approval_child
from written_by_0_5_5 import a_step, in_place_of_the_step, write

from prism_harness import (
    HarnessError,
    HarnessEvent,
    HarnessEvents,
    LlmResponse,
    LlmToolCall,
    ModeRegistry,
    RunBudget,
    RunContext,
    RunFailed,
    RunFinished,
    RunStarted,
    Session,
    SubagentRunner,
    ToolDenied,
    ToolRegistry,
    record_approval,
)
from prism_harness.plans.service import Plans
from prism_harness.plans.thread_facts import approval_decisions
from prism_harness.resume_rows import ended_approval_ids, paused_approval_row, pending_approval_ids
from prism_harness.session import outside_any_start
from prism_harness.thread_rows import assistant_row


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to use the network.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


READERS = (
    "mode",
    "binding",
    "refs",
    "depth",
    "ceiling",
    "run",
    "approval",
    "offer",
    "provisional",
    "plan_run",
    "paused",
    "plans",
    "delegation",
    "busy",
    "linked",
    "policy",
    "mark",
    "decided",
    "ran",
    "decision",
    "decision_same",
    "resume",
    "second_start",
    "host_turn",
    "supersede",
)
#: The columns that ACT (an entry point), not read; each is exercised only in
#: the phases its rule covers, ``-`` elsewhere.
ACTIONS = ("decision", "decision_same", "resume", "second_start", "host_turn", "supersede")
PHASES = (
    "before_gate",
    "run_started",
    "after_b",
    "own_run",
    "tool_denied",
    "at_run_finished",
    "after_task_row",
    "failing_undone",
    "failed_undone",
    "failing_undo_failed",
    "failed_undo_failed",
    "failing_kept",
    "failed_kept",
    "failing_write",
    "failed_write",
    "cancelled",
    "completes_plus",
)
SIDES = ("inside", "outside", "own_outside")
SCENARIOS = ("fresh", "confirmed", "parked", "repeated", "mixed")
#: A phase only some scenarios reach: a ToolDenied only for a call the task
#: row ended, so only for a child parked on one.
ONLY = {"tool_denied": ("parked", "repeated", "mixed")}


def _row(**cells: str) -> dict[str, str]:
    rest = cells.pop("rest", "?")
    return {reader: cells.get(reader, "-" if reader in ACTIONS else rest) for reader in READERS}


#: Outside, in the start's window: provisional, so absent, with the last
#: confirmed tree and plan ledger kept, and the delegation hold live.
_WINDOW_OUT = {
    "mode": "P",
    "binding": "A",
    "refs": "K",
    "depth": "A",
    "ceiling": "A",
    "run": "P",
    "approval": "P",
    "offer": "P",
    "provisional": "A",
    "plan_run": "P",
    "paused": "P",
    "plans": "P",
    "delegation": "A",
    "busy": "Y",
    "linked": "A",
    "policy": "P",
    "mark": "P",
    "decided": "P",
    "ran": "P",
}
#: Inside, in the window: what (b) committed; the approval and the paused row
#: are still the prior ones (the task row ends them).
_WINDOW_IN = {
    **dict.fromkeys(_WINDOW_OUT, "C"),
    "approval": "P",
    "paused": "P",
    "mark": "P",
    "decided": "P",
    "ran": "P",
}
#: Once the task row is in the thread, from any side: every call it ended
#: reads ended, its raw mark is stored, no decision on them stands, and
#: nothing ran.
_RECORDED = {
    **dict.fromkeys(_WINDOW_OUT, "C"),
    "approval": "E",
    "paused": "E",
    "mark": "E",
    "decided": "E",
    "ran": "P",
}
#: A failed start whose undo failed too: provisional for every reader, its
#: hold left to expire (charged in full then).
_UNDO_FAILED = dict(_WINDOW_OUT)
#: The start's run finished: no run in progress, its hold settled.
_FINISHED = {**_RECORDED, "plan_run": "0", "busy": "N"}
_PRIOR = {**dict.fromkeys(_WINDOW_OUT, "P"), "busy": "N"}
#: A completed start, then a host turn on the child: the start stands, the
#: child's run is the host turn's.
_LATER = {**_FINISHED, "run": "L"}

#: THE EXPECTED TABLE, written before the fix.
EXPECTED: dict[str, dict[str, dict[str, str]]] = {
    "before_gate": {
        "inside": _row(**_PRIOR, decision_same="P"),
        "outside": _row(**_PRIOR, decision="P"),
        "own_outside": _row(**_PRIOR, decision_same="P"),
    },
    "run_started": {
        "inside": _row(**_WINDOW_IN, decision_same="P", resume="R"),
        "outside": _row(**_WINDOW_OUT, decision="P", resume="R", second_start="D"),
        "own_outside": _row(**_WINDOW_OUT, decision_same="P", resume="R"),
    },
    "after_b": {
        "inside": _row(**_WINDOW_IN, decision_same="P", resume="R"),
        "outside": _row(**_WINDOW_OUT, decision="P", resume="R", second_start="D"),
        "own_outside": _row(**_WINDOW_OUT, decision_same="P", resume="R"),
    },
    "own_run": {
        "inside": _row(**_RECORDED, decision_same="E"),
        "outside": _row(**_RECORDED, decision="E", second_start="B", supersede="S"),
        "own_outside": _row(**_RECORDED, decision_same="E"),
    },
    "tool_denied": {
        "inside": _row(**_RECORDED, decision_same="E"),
        "outside": _row(**_RECORDED, decision="E", second_start="B"),
        "own_outside": _row(**_RECORDED, decision_same="E"),
    },
    # Inside the start's RunFinished listener: its run is over and settled,
    # and nothing it committed is undone.
    "at_run_finished": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E"),
        "own_outside": _row(**_FINISHED, decision_same="E"),
    },
    "after_task_row": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E", supersede="S"),
        "own_outside": _row(**_FINISHED, decision_same="E", host_turn="H"),
    },
    "failing_undone": {
        "inside": _row(**_PRIOR, decision_same="P"),
        "outside": _row(**_PRIOR, decision="P"),
        "own_outside": _row(**_PRIOR, decision_same="P"),
    },
    "failed_undone": {
        "inside": _row(**_PRIOR, decision_same="P"),
        "outside": _row(**_PRIOR, decision="P"),
        "own_outside": _row(**_PRIOR, decision_same="P"),
    },
    "failing_undo_failed": {
        "inside": _row(**_UNDO_FAILED, decision_same="P"),
        "outside": _row(**_UNDO_FAILED, decision="P"),
        "own_outside": _row(**_UNDO_FAILED, decision_same="P"),
    },
    "failed_undo_failed": {
        "inside": _row(**_UNDO_FAILED, decision_same="P"),
        "outside": _row(**_UNDO_FAILED, decision="P"),
        "own_outside": _row(**_UNDO_FAILED, decision_same="P"),
    },
    # Failed AFTER its task row (its model request raised): the start stands.
    "failing_kept": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E"),
        "own_outside": _row(**_FINISHED, decision_same="E"),
    },
    "failed_kept": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E"),
        "own_outside": _row(**_FINISHED, decision_same="E", host_turn="H"),
    },
    # A store failure right after the task-row write (the lock's release):
    # the write landed, so nothing is undone (round 13, ZB).
    "failing_write": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E"),
        "own_outside": _row(**_FINISHED, decision_same="E"),
    },
    "failed_write": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E"),
        "own_outside": _row(**_FINISHED, decision_same="E", host_turn="H"),
    },
    # Cancelled inside its run before its first model step: a committed
    # start still records its task (a stop never refuses it) and takes no
    # model step.
    "cancelled": {
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_FINISHED, decision="E"),
        "own_outside": _row(**_FINISHED, decision_same="E"),
    },
    "completes_plus": {
        # The start's own Session object keeps its cached view of the run it
        # ran; the host turn ran on another object.
        "inside": _row(**_FINISHED, decision_same="E"),
        "outside": _row(**_LATER, decision="E"),
        "own_outside": _row(**_LATER, decision_same="E", host_turn="H"),
    },
}


def table_markdown() -> str:
    """The expected table as markdown, for the PR body."""
    lines = [
        "| phase | side | " + " | ".join(READERS) + " |",
        "|---|---|" + "---|" * len(READERS),
    ]
    for phase in PHASES:
        for side in SIDES:
            cells = EXPECTED[phase][side]
            lines.append(f"| {phase} | {side} | " + " | ".join(cells[r] for r in READERS) + " |")
    return "\n".join(lines)


# -- the readers -------------------------------------------------------------------

#: Plans on for ``work``, off for ``free`` and for no mode: the plan reader
#: follows the mode each side reads.
_PLAN_MODES = ModeRegistry(
    {
        "default": "free",
        "modes": {
            "work": {"system_prompt": "Work.", "tools": ["echo"], "plans": True},
            "free": {"system_prompt": "Free.", "tools": ["lookup"]},
        },
    }
)


def _plans() -> Plans:
    plans = Plans({"enabled": True})
    plans._modes = _PLAN_MODES  # the registry the runtime would hand it
    return plans


def _refs(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None

    def pair(found: object, first: str, second: str) -> dict[str, str] | None:
        if not isinstance(found, dict):
            return None
        a, b = found.get(first), found.get(second)
        ok = isinstance(a, str) and a and isinstance(b, str) and b
        return {first: a, second: b} if ok else None  # type: ignore[dict-item]

    return {
        "tree": pair(value.get("tree"), "session", "run"),
        "plan_ledger": pair(value.get("plan_ledger"), "session", "plan"),
    }


def _decision(session: Session, approval: str | None) -> str:
    """A yes: refused, ``recorded``, or ``accepted`` where the same yes stands already and
    the stored rows are equal before and after it."""
    before = [entry.message for entry in session.thread().messages()]
    try:
        record_approval(session, approval or "apr_none", True)
    except HarnessError as error:
        return str(error.code)
    after = [entry.message for entry in session.thread().messages()]
    return "accepted" if after == before else "recorded"


def _resume(world: World, session: Session) -> str:
    before = len(world.requests)
    try:
        world.runtime.send(session, "")
    except HarnessError as error:
        return f"{error.code}:{len(world.requests) - before}"
    return f"ran:{len(world.requests) - before}"


def _host_turn(world: World, session: Session) -> str:
    world.queue.clear()
    world.text("Host turn.")
    before = len(world.requests)
    try:
        world.runtime.send(session, "More.")
    except HarnessError as error:
        return f"{error.code}:{len(world.requests) - before}"
    finally:
        world.queue.clear()
    return f"ran:{len(world.requests) - before}"


def _supersede(world: World) -> tuple[str, int]:
    """A host's user row on the child's thread, recorded by ANOTHER worker
    (another OS thread, its own harness objects over the same disk), while
    the phase is in progress. What it returned, and how many replaced
    denials it added."""
    other = World()
    other.directory = world.directory
    other.fresh()
    before = _superseded_rows(world)
    found: dict[str, str] = {}

    def record() -> None:
        try:
            other.child("worker").thread().record([{"type": "user", "content": "Host."}])
            found["outcome"] = "recorded"
        except HarnessError as error:
            found["outcome"] = str(error.code)

    worker = threading.Thread(target=record, daemon=True)
    worker.start()
    worker.join(60)
    return found.get("outcome", "hung"), _superseded_rows(world) - before


def _superseded_rows(world: World) -> int:
    return sum(
        1
        for entry in world.child("worker").thread().messages()
        if "harness_superseded" in entry.message or "harness_replaced_step" in entry.message
    )


def raw_marks(world: World) -> list[str]:
    """Every ended mark on the child's thread as the EXACT text stored on
    disk, never re-serialised."""
    found: list[str] = []
    decoder = json.JSONDecoder()
    key = '"harness_ended_by_start": '
    for name, text in stored(world).items():
        if not name.endswith("::sub::worker:thread"):
            continue
        at = text.find(key)
        while at != -1:
            begin = at + len(key)
            _, end = decoder.raw_decode(text, begin)
            found.append(text[begin:end])
            at = text.find(key, end)
    return found


def _second_start(world: World) -> tuple[str, bool, int]:
    before, requests = stored(world), len(world.requests)
    parent = world.root()
    subagent = world.runtime.mode_for(parent).subagents["worker"]
    result = SubagentRunner(world.harness, world.runtime).run(
        subagent, parent, RunContext.root("second", RunBudget(8)), "root3", "Second."
    )
    return result.outcome, stored(world) == before, len(world.requests) - requests


def _policy(world: World, session: Session) -> list[str]:
    """The offered tools a call to would ask a person first: the mode's
    approval list under the host's tool policy, in the mode this side reads."""
    try:
        mode = world.runtime.mode_for(session)
    except Exception:  # noqa: BLE001 - a mode that does not resolve gates nothing
        return []
    return sorted(
        tool["name"]
        for tool in world.runtime.effective_tools(session)
        if mode.needs_approval(tool["name"])
    )


def read(
    world: World,
    session: Session,
    side: str,
    approval: str | None,
    acts: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Every reader on ``session``, and the actions ``acts`` names."""
    run = session.run()
    # As every reader takes them (G-387 round 16): marks count only with the
    # harness flag, which bare messages do not carry.
    rows = world.child("worker").thread().rows()
    found: dict[str, Any] = {
        "mode": session.mode(),
        "binding": session.child_binding(),
        "refs": session.child_refs(),
        "depth": session.child_depth(),
        "ceiling": session.child_ceiling(),
        "run": run.get("id") if isinstance(run, dict) else None,
        "approval": (
            tuple(pending_approval_ids(rows)),
            approval is not None and approval in ended_approval_ids(rows),
        ),
        "offer": sorted(tool["name"] for tool in world.runtime.effective_tools(session)),
        "provisional": session.child_provisional(),
        "plan_run": _plans().run_id(session),
        "paused": paused_approval_row(rows) is not None,
        "plans": _plans().enabled_for(session),
        "delegation": isinstance(session._child_field("child_steps"), dict),
        "busy": session.child_live_hold(world.runtime.plans.now(), world.runtime.lock_ttl(session)),
        "linked": session.child_refs() is not None,
        "policy": _policy(world, session),
        "mark": raw_marks(world),
        "decided": approval_decisions(rows).get(approval) if approval is not None else None,
        "ran": tuple(world.ran),
    }
    if "decision" in acts:
        found["decision"] = _decision(world.child("worker"), approval)
    if "decision_same" in acts:
        found["decision_same"] = _decision(session, approval)
    if "resume" in acts:
        found["resume"] = _resume(world, session)
    if "second_start" in acts:
        found["second_start"] = _second_start(world)
    if "host_turn" in acts:
        found["host_turn"] = _host_turn(world, session)
    if "supersede" in acts:
        found["supersede"] = _supersede(world)
    return found


# -- the scenarios -------------------------------------------------------------------


def _parked_on(world: World, *calls: tuple[str, str, dict[str, Any]]) -> list[str]:
    """The worker child, started by the runner, parks on the step given.

    Two calls under one id are a step only version 0.5.5 stored: the child parks on
    one call, and that version's step takes its place."""
    repeated = len({call_id for call_id, _, _ in calls}) < len(calls)
    first = (("c1", "echo", {"n": 1}),) if repeated else calls
    world.queue.append(
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall(call_id, name, args) for call_id, name, args in first],
        )
    )
    parent = world.root()
    subagent = world.runtime.mode_for(parent).subagents["worker"]
    SubagentRunner(world.harness, world.runtime).run(
        subagent, parent, RunContext.root("root", RunBudget(8)), "root", "go"
    )
    if repeated:
        in_place_of_the_step(world.fresh().child("worker"), [LlmToolCall(*each) for each in calls])
        world.fresh()
    return pending_approval_ids(
        [entry.message for entry in world.child("worker").thread().messages()]
    )


def _unanswerable(world: World) -> None:
    child = world.child("worker")
    drop_child_field(child, "child_binding")
    rewrite_paused_row(child, lambda row: row.pop("harness_binding", None))


def _scenario(name: str) -> tuple[World, str | None, list[str]]:
    """A world whose worker child is in the scenario's state, the approval
    it is parked on (or None), and every approval the start will end."""
    world = World()
    approval: str | None = None
    ending: list[str] = []
    if name == "confirmed":
        assert "Child answer." in start(world, "direct", "First.")
        world.child("worker").using_mode("free")
    elif name == "parked":
        approval = dead_approval_child(world)
        ending = [approval]
        world.child("worker").using_mode("free")
    elif name == "repeated":
        ending = _parked_on(world, ("dup", "echo", {"n": 1}), ("dup", "echo", {"n": 2}))
        assert len(ending) == 2
        approval = ending[0]
        _unanswerable(world)
        world.child("worker").using_mode("free")
    elif name == "mixed":
        ending = _parked_on(world, ("dup", "echo", {"n": 1}), ("dup", "lookup", {"n": 9}))
        assert len(ending) == 1
        assert world.ran == []  # the lookup ran in the turn version 0.5.5 stored
        approval = ending[0]
        # A person answers while the approval is answerable.
        record_approval(world.fresh().child("worker"), approval, True)
        _unanswerable(world)
        world.child("worker").using_mode("free")
    world.fresh()
    world.queue.clear()
    return world, approval, ending


def _acts(phase: str, side: str) -> tuple[str, ...]:
    return tuple(name for name in ACTIONS if EXPECTED[phase][side][name] != "-")


@cache
def observed(scenario: str, outcome: str) -> dict[str, Any]:
    """One runner start onto the scenario's child: ``success``, ``undone``
    (fails after (b), its undo lands) or ``undo_failed``. What every reader
    returned, by phase and side, and the values each symbol stands for."""
    world, approval, ending = _scenario(scenario)
    outside = world.child("worker")
    prior = read(world, outside, "outside", approval, ("decision",))
    prior["decision_same"] = prior["decision"]
    reads: dict[str, dict[str, dict[str, Any]]] = {}
    own: list[Session] = []
    committed: dict[str, Any] = {}
    child_run: list[str] = []

    def every(phase: str, session: Session) -> None:
        def side(name: str) -> dict[str, Any]:
            return read(
                world,
                session if name != "outside" else world.child("worker"),
                name,
                approval,
                _acts(phase, name),
            )

        found = {"inside": side("inside"), "outside": side("outside")}
        with outside_any_start():
            found["own_outside"] = side("own_outside")
        reads[phase] = found

    original_hold = Session.child_live_hold
    original_start = Session.start_child
    original_context = Plans.context

    reading = outcome == "success"
    # A completed start followed by a host turn needs a step left for it.
    context = RunContext.root("host", RunBudget(2 if outcome == "completes_plus" else 1))
    gate: list[Session] = []

    def at_the_gate(self: Session, *args: Any) -> bool:
        if reading and is_child(self) and not own and not gate:
            gate.append(self)
            every("before_gate", self)
        return original_hold(self, *args)

    def commit_b(self: Session, run_id: str, *args: Any, **kwargs: Any) -> Any:
        handle = original_start(self, run_id, *args, **kwargs)
        if is_child(self) and not own:
            own.append(self)
            child_run.append(run_id)
            raw = self._durable.get(f"{self.key()}:child")  # a store reader
            assert isinstance(raw, dict)
            committed.update(
                {
                    "binding": raw.get("child_binding"),
                    "refs": _refs(raw.get("child_refs")),
                    "depth": raw.get("child_depth"),
                    "ceiling": raw.get("child_ceiling"),
                    "run": run_id,
                    "plan_run": run_id,
                }
            )
        return handle

    def in_the_window(self: Plans, session: Session, prompt: str, *args: Any) -> str:
        if reading and own and session is own[0] and "after_b" not in reads:
            every("after_b", session)
            world.on_request = lambda: every("own_run", own[0])
        return original_context(self, session, prompt, *args)

    def listener(event: HarnessEvent) -> None:
        if not own or getattr(event, "run_id", None) != child_run[0]:
            return
        if isinstance(event, RunStarted) and reading:
            every("run_started", own[0])
        elif isinstance(event, ToolDenied) and reading and "tool_denied" not in reads:
            every("tool_denied", own[0])
        elif isinstance(event, RunFinished) and reading:
            every("at_run_finished", own[0])
        elif isinstance(event, RunStarted) and outcome == "cancelled":
            context.ledger.cancel("Stopped by the host.")
        elif isinstance(event, RunFailed):
            every(
                {
                    "undone": "failing_undone",
                    "fails_after": "failing_kept",
                    "write_failed": "failing_write",
                }.get(outcome, "failing_undo_failed"),
                own[0],
            )

    events = HarnessEvents()
    events.listen(listener)
    world.runtime._events = events

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Session, "child_live_hold", at_the_gate)
        patch.setattr(Session, "start_child", commit_b)
        patch.setattr(Plans, "context", in_the_window)
        if outcome == "fails_after":

            def down() -> None:
                raise OSError("provider down")

            world.on_request = down
        if outcome == "write_failed":
            _fail_after_the_task_row(patch)
        if outcome in ("undone", "undo_failed"):
            # Once: the start's own tool resolution fails, the readers after it do not.
            failures = [OSError("down")]
            resolve = ToolRegistry.resolve_detailed

            def failing_once(self: ToolRegistry, names: Any, session: Session | None = None) -> Any:
                if session is not None and is_child(session) and failures:
                    raise failures.pop()
                return resolve(self, names, session)

            patch.setattr(ToolRegistry, "resolve_detailed", failing_once)
        if outcome == "undo_failed":
            fail_the_undo(patch)
        world.text("Child answer.")
        result = direct(world, world.root(), context, "Matrix.")
    assert result.outcome == _OUTCOME.get(outcome, "failed"), result.text
    later: list[str] = []
    if outcome == "completes_plus":
        world.queue.clear()
        world.text("Host turn.")
        later.append(world.fresh().runtime.send(world.child("worker"), "More.").run_id)
        world.queue.clear()
    finished = {
        "success": "after_task_row",
        "undone": "failed_undone",
        "fails_after": "failed_kept",
        "write_failed": "failed_write",
        "cancelled": "cancelled",
        "completes_plus": "completes_plus",
    }.get(outcome, "failed_undo_failed")
    every(finished, own[0])

    kept = prior["refs"] if prior["refs"] is not None else {"tree": None, "plan_ledger": None}
    work = world.child("worker")
    approved = scenario == "mixed"
    values = {
        "P": prior,
        "A": {
            "binding": None,
            "depth": 0,
            "ceiling": None,
            "provisional": True,
            "delegation": False,
            "linked": True,
        },
        "K": {"refs": kept},
        "E": {
            "approval": ((), approval is not None),
            "paused": False,
            # Where a person said yes before the start, the same yes changes nothing.
            **dict.fromkeys(
                ("decision", "decision_same"),
                "accepted" if approved else "approval_not_pending",
            ),
            # The exact bytes the store holds: the reference shape, the
            # ended approvals in call order.
            "mark": ['{"approval_ids": [' + ", ".join(f'"{each}"' for each in ending) + "]}"]
            if ending
            else [],
            "decided": None,
        },
        "C": {
            **committed,
            "mode": "work",
            "offer": sorted(tool["name"] for tool in world.runtime.effective_tools(work, "work")),
            "provisional": False,
            "plans": True,
            "delegation": True,
            "busy": True,
            "linked": True,
            "policy": ["echo"],
        },
        "Y": dict.fromkeys(READERS, True),
        "N": dict.fromkeys(READERS, False),
        "0": dict.fromkeys(READERS, None),
        # With a yes that stands the resume and the start wait for the session's lock.
        "R": {"resume": f"{'session_locked' if approved else 'child_binding_missing'}:0"},
        "D": {"second_start": ("failed" if approved else "denied", True, 0)},
        "B": {"second_start": ("denied", True, 0)},
        "S": {"supersede": ("recorded", 0)},
        "H": {"host_turn": _HOST_TURN.get(outcome)},
        "L": {"run": later[0] if later else None},
    }
    return {"reads": reads, "values": values}


#: A host turn on the child once the start stands: it is never refused as
#: unbound. It runs one model step when the delegation's ceiling has a step
#: left (the start took none), and is refused for the spent ceiling when the
#: start (and, for ``completes_plus``, the host turn after it) took them all.
_HOST_TURN = {
    "success": "run_not_permitted:0",
    "fails_after": "ran:1",
    "write_failed": "ran:1",
    "completes_plus": "run_not_permitted:0",
}

#: The framed outcome each start outcome reports to its parent.
#: A cancelled context stops the child before its first model step: the
#: parent is told it stopped early (``exhausted``, "its run was cancelled").
_OUTCOME = {"success": "completed", "completes_plus": "completed", "cancelled": "exhausted"}


def _fail_after_the_task_row(patch: pytest.MonkeyPatch) -> None:
    """The child's lock returns from the write that recorded the start's task
    row, then fails (a store outage on its release)."""
    original = Session.lock
    armed = [True]

    def lock(self: Session, callback: Any, *args: Any) -> Any:
        result = original(self, callback, *args)
        if (
            armed[0]
            and is_child(self)
            and any(
                entry.message.get("type") == "user" and entry.message.get("content") == "Matrix."
                for entry in self.thread().messages()
            )
        ):
            armed[0] = False
            raise OSError("store down")
        return result

    patch.setattr(Session, "lock", lock)


_RUN_OF = {
    "before_gate": "success",
    "run_started": "success",
    "after_b": "success",
    "own_run": "success",
    "tool_denied": "success",
    "at_run_finished": "success",
    "after_task_row": "success",
    "failing_undone": "undone",
    "failed_undone": "undone",
    "failing_undo_failed": "undo_failed",
    "failed_undo_failed": "undo_failed",
    "failing_kept": "fails_after",
    "failed_kept": "fails_after",
    "failing_write": "write_failed",
    "failed_write": "write_failed",
    "cancelled": "cancelled",
    "completes_plus": "completes_plus",
}

CELLS = [
    (scenario, phase, side)
    for scenario in SCENARIOS
    for phase in PHASES
    for side in SIDES
    if scenario in ONLY.get(phase, SCENARIOS)
]


@pytest.mark.parametrize(("scenario", "phase", "side"), CELLS)
def test_the_invariant_matrix(scenario: str, phase: str, side: str) -> None:
    found = observed(scenario, _RUN_OF[phase])
    assert phase in found["reads"], f"{phase} was never reached"
    got = found["reads"][phase][side]
    wrong: dict[str, Any] = {}
    for reader in READERS:
        symbol = EXPECTED[phase][side][reader]
        if symbol == "-":
            continue
        expected = found["values"][symbol][reader]
        if got[reader] != expected:
            wrong[reader] = {"symbol": symbol, "expected": expected, "got": got[reader]}
    assert wrong == {}


def test_the_table_covers_every_cell() -> None:
    for phase in PHASES:
        for side in SIDES:
            assert set(EXPECTED[phase][side]) == set(READERS)
            assert "?" not in EXPECTED[phase][side].values()


def test_two_starts_onto_one_child_in_one_parent_step_run_in_turn() -> None:
    """A second start in the SAME parent step: the two delegations run one
    after the other, each records its own task row, and the child's records
    are the second's."""
    world = World()
    world.calls(("worker", {"task": "First task."}), ("worker", {"task": "Second task."}))
    world.text("First answer.")
    world.text("Second answer.")
    world.text("Root done.")

    response = world.runtime.send(world.root(), "Go")

    assert response.finish_reason == "stop"
    following = str(world.requests[-1].messages)
    assert "First answer." in following and "Second answer." in following
    child = world.fresh().child("worker")
    tasks = [
        (entry.run_id, entry.message.get("content"))
        for entry in child.thread().messages()
        if entry.message.get("type") == "user"
    ]
    assert [content for _, content in tasks] == ["First task.", "Second task."]
    assert len({run_id for run_id, _ in tasks}) == 2
    run = child.run()
    assert isinstance(run, dict) and run["id"] == tasks[-1][0]
    assert not child.child_provisional()
    assert child.child_binding() is not None


# -- THE RESOLUTION MATRIX (G-404, G-387 round 14) --------------------------------------
#
# A root parked on one gated call (``echo``, argument n=1), approved. One
# action, in one phase, from one side, then a resume settles the step:
#
# - phases: ``parked`` (after the decision, before the resume), ``resolving``
#   (inside the approved call, its started row recorded; G-387 round 15) and
#   ``resolved`` (after the resume);
# - sides: ``same`` (the worker running the resume: inside the approved tool
#   while resolving) and ``other`` (another worker: another OS thread, its own
#   harness objects over the same disk);
# - actions: a host ``user`` row, an assistant ``text`` row, an assistant
#   ``step`` row with a tool call, a ``new_message`` through the harness, a
#   ``decision`` on the approval, a host row carrying the start's ENDED mark
#   then a user row (``ended_mark``, Z2: the ended-by-start channel is the
#   runtime's alone, so it never skips a denial), and a host row FORGING the
#   started and answers-step marks (``forged_mark``: read as if absent).
# - round 16: a host row FORGING the superseded mark alone
#   (``superseded_mark``); a host user row recorded under the parked step's
#   OWN run id (``forged_run``: a caller-passed run id is always outside); a
#   RAW denial row (``raw_deny``: it counts only while the call has neither a
#   started row nor a result); a copy of the step whose ``tool_calls`` are a
#   JSON string (``g408_copy``: a text row, G-408); and a copy whose call's
#   arguments changed under the SAME request (``binding``: the request binds
#   the call the person was shown, so the copy's call never runs on it).
#
# Read after it: what the action returned, every outcome of the gated call,
# whether its approval reads as replaced, the decision standing for it, and
# what ran. ``-`` is a cell no caller can reach without deadlocking itself:
# the worker holding the session lock waiting on that same lock (a decision,
# which keeps the decision guard). Since round 15 NO row waits on, or is
# refused by, a resolution in progress: a started call is answered-in-progress,
# and keeps its one real result. A new message meanwhile is refused.

RESOLUTION_PHASES = ("parked", "resolving", "resolved")
RESOLUTION_SIDES = ("same", "other")
RESOLUTION_ACTIONS = (
    "user",
    "text",
    "step",
    "new_message",
    "decision",
    "ended_mark",
    "forged_mark",
    "superseded_mark",
    "forged_run",
    "raw_deny",
    "g408_copy",
    "binding",
)

_RAN = ["echo:1"]
_REPLACED = ["Tool call was not run because a later step replaced it"]


def _cell(acted: str, outcomes: list[str], replaced: bool, decided: bool | None) -> dict[str, Any]:
    return {
        "acted": acted,
        "outcomes": outcomes,
        "replaced": replaced,
        "decided": decided,
        "ran": [("echo", 1)] if outcomes == _RAN else [],
        # G-387 round 17: every request a provider was SENT answers every
        # call of every step it holds, once, in that step's own result run.
        "sent": [],
    }


#: Expected, written before the fix.
_SUPERSEDED_CELL = _cell("recorded", _REPLACED, True, None)
_RAN_CELL = _cell("recorded", _RAN, False, True)

RESOLUTION_EXPECTED: dict[tuple[str, str, str], dict[str, Any] | None] = {}
for _side in RESOLUTION_SIDES:
    for _action in ("user", "text", "step"):
        RESOLUTION_EXPECTED[("parked", _side, _action)] = _SUPERSEDED_CELL
        # Recorded at once, never refused: the running call keeps its result.
        RESOLUTION_EXPECTED[("resolving", _side, _action)] = _RAN_CELL
        RESOLUTION_EXPECTED[("resolved", _side, _action)] = _RAN_CELL
    # The approved call is carried out first, then the message is sent.
    RESOLUTION_EXPECTED[("parked", _side, "new_message")] = _RAN_CELL
    # While the call runs the message is refused and nothing of it is stored.
    RESOLUTION_EXPECTED[("resolving", _side, "new_message")] = _cell(
        "session_locked" if _side == "same" else "run_live", _RAN, False, True
    )
    RESOLUTION_EXPECTED[("resolved", _side, "new_message")] = _RAN_CELL
    # Z2: the user row after a forged ended mark still denies the open call.
    # A host row's mark is never honoured (G-387 round 16, ONE TRUST
    # SIGNAL): on a call that ran it hides nothing, not even its decision
    # (round 15 read it ended, decided None).
    RESOLUTION_EXPECTED[("parked", _side, "ended_mark")] = _SUPERSEDED_CELL
    RESOLUTION_EXPECTED[("resolving", _side, "ended_mark")] = _RAN_CELL
    # After the run's own answer the mark names no approval: nothing changes.
    RESOLUTION_EXPECTED[("resolved", _side, "ended_mark")] = _RAN_CELL
    # A forged started row changes nothing: the call runs, once. Nor does a
    # forged superseded mark (round 16).
    for _phase in RESOLUTION_PHASES:
        RESOLUTION_EXPECTED[(_phase, _side, "forged_mark")] = _RAN_CELL
        RESOLUTION_EXPECTED[(_phase, _side, "superseded_mark")] = _RAN_CELL
    # A host row under the step's own run id supersedes exactly as one with
    # none (round 16), and the copies supersede as a text row and a step do.
    for _action in ("forged_run", "g408_copy", "binding"):
        RESOLUTION_EXPECTED[("parked", _side, _action)] = _SUPERSEDED_CELL
        RESOLUTION_EXPECTED[("resolving", _side, _action)] = _RAN_CELL
        RESOLUTION_EXPECTED[("resolved", _side, _action)] = _RAN_CELL
    # A raw denial before anything acted on the approval stands (G-401 (d)):
    # the call is denied, its reason its one outcome. Once the call started
    # or ran it is not the decision that stood (round 16): nothing changes.
    RESOLUTION_EXPECTED[("parked", _side, "raw_deny")] = _cell("recorded", ["raw"], False, False)
    RESOLUTION_EXPECTED[("resolving", _side, "raw_deny")] = _RAN_CELL
    RESOLUTION_EXPECTED[("resolved", _side, "raw_deny")] = _RAN_CELL
    # The same yes again says nothing new: no error, nothing stored, no second run.
    RESOLUTION_EXPECTED[("parked", _side, "decision")] = _RAN_CELL
    RESOLUTION_EXPECTED[("resolved", _side, "decision")] = _RAN_CELL
# Another worker's decision WAITS for the resolver (the decision guard keeps
# the session lock), then finds the same yes stored.
RESOLUTION_EXPECTED[("resolving", "other", "decision")] = _RAN_CELL
RESOLUTION_EXPECTED[("resolving", "same", "decision")] = None

_ROWS: dict[str, dict[str, Any]] = {
    "user": {"type": "user", "content": "Host row."},
    "text": {"type": "assistant", "content": "Host text.", "tool_calls": []},
    "step": {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "later", "name": "lookup", "arguments": {"n": 7}}],
        "tool_approval_requests": [],
    },
}


class _Resolving(World):
    """The World whose ``echo`` runs host code (once) while it runs."""

    def __init__(self) -> None:
        self.during: Callable[[], None] | None = None
        self.ran_with: list[tuple[str, Any]] = []
        super().__init__()

    def _runtime(self) -> Any:
        runtime = super()._runtime()
        world = self

        class Echo:
            name = "echo"

            def handle(self, args: dict[str, Any]) -> Any:
                world.ran_with.append(("echo", args.get("n")))
                hook, world.during = world.during, None
                if hook is not None:
                    hook()
                return f"echo:{args.get('n')}"

        runtime._tools.register(Echo())
        return runtime


def _act(world: _Resolving, action: str, approval: str) -> str:
    try:
        if action == "decision":
            record_approval(world.root(), approval, True)
        elif action == "new_message":
            world.queue.append(LlmResponse(text="Answer.", finish_reason="stop"))
            world.runtime.send(world.root(), "A new message.")
        elif action == "ended_mark":
            forged: dict[str, Any] = {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [],
                "harness_ended_by_start": {"approval_ids": [approval]},
            }
            world.root().thread().record([forged, dict(_ROWS["user"])])
        elif action == "superseded_mark":
            forged = {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [],
                "harness_superseded": {"approval_ids": [approval]},
                "harness": True,
            }
            world.root().thread().record([forged], _parked_run(world))
        elif action == "forged_run":
            world.root().thread().record([dict(_ROWS["user"])], _parked_run(world))
        elif action == "raw_deny":
            denial = {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [
                    {"approval_id": approval, "approved": False, "reason": "raw"}
                ],
            }
            world.root().thread().record([denial], _parked_run(world))
        elif action in ("g408_copy", "binding"):
            thread = world.root().thread()
            step = next(e for e in thread.messages() if e.message["type"] == "assistant")
            copy = dict(step.message)
            copy["tool_calls"] = (
                '[{"id": "c1", "name": "echo", "arguments": {"n": 1}}]'
                if action == "g408_copy"
                else [{**copy["tool_calls"][0], "arguments": {"n": 666}}]
            )
            thread.record([copy])
        elif action == "forged_mark":
            thread = world.root().thread()
            step = next(e for e in thread.messages() if e.message["type"] == "assistant")
            started: dict[str, Any] = {
                "type": "tool_result",
                "tool_results": [],
                "tool_approval_responses": [],
                "harness_started": {
                    "tool_call_id": "c1",
                    "tool_name": "echo",
                    "approval_id": approval,
                },
                "harness_answers_step": {"position": step.position},
                "harness": True,
            }
            thread.record([started])
        else:
            world.root().thread().record([dict(_ROWS[action])])
    except HarnessError as error:
        return str(error.code)
    return "recorded"


def _parked_run(world: _Resolving) -> str | None:
    """The run id the parked step was recorded under."""
    return next(
        entry.run_id
        for entry in world.root().thread().messages()
        if entry.message["type"] == "assistant"
    )


def _resolution(phase: str, side: str, action: str) -> dict[str, Any]:
    world = _Resolving()
    world.queue.append(
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("c1", "echo", {"n": 1})],
        )
    )
    parked = world.runtime.send(world.root(), "Go")
    approval = parked.pending_approvals[0].id
    record_approval(world.fresh().root(), approval, True)
    acted: list[str] = []
    others: list[_Resolving] = []

    def act() -> None:
        if side == "same":
            acted.append(_act(world, action, approval))
            return
        other = _Resolving()
        other.directory = world.directory
        other.fresh()
        reached = threading.Event()
        found: dict[str, str] = {}

        def run() -> None:
            found["acted"] = _act(other, action, approval)
            reached.set()

        worker = threading.Thread(target=run, daemon=True)
        original = Session.lock

        def lock(self: Session, *args: Any, **kwargs: Any) -> Any:
            if threading.current_thread() is worker:
                reached.set()  # it waits here, on the lock the resolver holds
            return original(self, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Session, "lock", lock)
            worker.start()
            assert reached.wait(60)
        if phase != "resolving" or action == "new_message":
            worker.join(60)
        acted.append("pending")
        world.waiting = (worker, found)  # type: ignore[attr-defined]
        others.append(other)

    if phase == "parked":
        act()
    world.text("Done.")
    world.fresh()
    if phase == "resolving":
        world.during = act
    world.runtime.send(world.root(), "")
    if phase == "resolved":
        act()
    waiting = getattr(world, "waiting", None)
    if waiting is not None:
        waiting[0].join(60)
        acted[-1] = waiting[1].get("acted", "hung")

    rows = [entry.message for entry in world.fresh().root().thread().messages()]
    outcomes = [
        entry["result"]
        for row in rows
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry["tool_call_id"] == "c1" and entry["args"].get("n") == 1
    ]
    from prism_harness.resume_rows import superseded_approval_ids

    return {
        "acted": acted[0] if acted else "never",
        "outcomes": outcomes,
        # Read as every reader takes the rows (G-387 round 16): the
        # harness's marks count only with its own flag.
        "replaced": approval in superseded_approval_ids(world.fresh().root().thread().rows()),
        "decided": approval_decisions(world.fresh().root().thread().rows()).get(approval),
        # In either worker.
        "ran": [*world.ran_with, *(call for other in others for call in other.ran_with)],
        "sent": _sent_problems(world),
    }


def _sent_problems(world: World) -> list[str]:
    """Every provider request the world was sent, plus the next turn's, each
    checked by the round-17 rule (:func:`test_review_r16_items.misplaced`)."""
    from test_review_r16_items import misplaced

    world.text("Later answer.")
    try:
        world.fresh().runtime.send(world.root(), "Later.")
    except HarnessError:
        pass
    return [
        f"request {number}: {problem}"
        for number, request in enumerate(world.requests)
        for problem in misplaced(list(request.messages))
    ]


RESOLUTION_CELLS = [
    (phase, side, action)
    for phase in RESOLUTION_PHASES
    for side in RESOLUTION_SIDES
    for action in RESOLUTION_ACTIONS
    if RESOLUTION_EXPECTED[(phase, side, action)] is not None
]


@pytest.mark.parametrize(("phase", "side", "action"), RESOLUTION_CELLS)
def test_the_resolution_matrix(phase: str, side: str, action: str) -> None:
    expected = RESOLUTION_EXPECTED[(phase, side, action)]
    assert expected is not None
    assert _resolution(phase, side, action) == expected


def test_the_resolution_table_covers_every_cell() -> None:
    for phase in RESOLUTION_PHASES:
        for side in RESOLUTION_SIDES:
            for action in RESOLUTION_ACTIONS:
                assert (phase, side, action) in RESOLUTION_EXPECTED


# -- the placement matrix (G-387 round 17) -------------------------------------------
#
# For every action a host or a tool can take WHILE a call runs (or, for the
# ``asked`` phase, when the step's gated approval is asked, before its ungated
# calls start), approved and ungated: whether the run stopped, every call's
# outcomes (exactly one each), what ran, and every request a provider was SENT
# checked by the one rule real providers hold it to (each call answered once,
# in its own step's result run). Expected values written before the fix.

PLACEMENT_GATING = ("approved", "ungated")
PLACEMENT_ACTIONS = (
    "user",
    "text",
    "user_text",
    "system",
    "nested_plain",
    "nested_park",
    "host_step_none",
    "host_step_outer",
    "host_step_other",
)
PLACEMENT_PHASES = ("running", "asked")


def _placement_expected(phase: str, gating: str, action: str) -> dict[str, Any] | None:
    if phase == "asked":
        # The approval is asked of the gated sibling; the row lands before
        # the ungated call starts. Only rows a listener writes apply.
        if gating != "ungated" or action not in ("user", "text", "user_text", "system"):
            return None
        replaced = action != "system"
        return {
            "stopped": None,
            "outcomes": {
                "u1": [_REPLACED[0]] if replaced else ["lookup:1"],
                # Asked, so it gets its outcome when the next turn begins.
                "c2": [],
            },
            "ran": [] if replaced else [("lookup", 1)],
            "reported_dead": [],
            "sent": [],
        }
    ran_tool = "echo" if gating == "approved" else "lookup"
    # A turn from inside a call that a person approved is refused; the tool does not
    # catch that, so the error is what its call reads.
    refused = gating == "approved" and action.startswith("nested")
    parks = not refused and (action == "nested_park" or action.startswith("host_step"))
    outcome = (
        f"The tool failed: {HarnessError.session_locked('', 0)}" if refused else f"{ran_tool}:1"
    )
    return {
        "stopped": "parked_elsewhere" if parks else None,
        "outcomes": {"c1": [outcome]},
        "ran": [(ran_tool, 1)],
        "reported_dead": [],
        "sent": [],
    }


def _placement(phase: str, gating: str, action: str) -> dict[str, Any]:
    from test_repeated_call_ids_in_a_step import say
    from test_review_r16_items import Both, _concurrent

    from prism_harness import HarnessEvents
    from prism_harness.events import ToolApprovalAsked
    from prism_harness.runtime import current_turn_run_id

    world = Both()
    world.config = {"lock_wait": 0}
    world.fresh()

    def act() -> None:
        if action.startswith("host_step"):
            which = action.removeprefix("host_step_")
            outer = current_turn_run_id(world.root().key())
            run = {"none": None, "outer": outer, "other": "run_other"}[which]
            world.root().thread().record(
                [
                    {
                        "type": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "h9", "name": "echo", "arguments": {"n": 9}}],
                        "tool_approval_requests": [{"approval_id": "apr_h9", "tool_call_id": "h9"}],
                    }
                ],
                run,
            )
        else:
            _concurrent(world, action)

    calls: tuple[tuple[str, str, dict[str, Any]], ...]
    if phase == "asked":
        bus = HarnessEvents()
        fired: list[int] = []

        def listener(event: object) -> None:
            if isinstance(event, ToolApprovalAsked) and not fired:
                fired.append(1)
                act()

        bus.listen(listener)
        world.runtime._events = bus
        calls = (("u1", "lookup", {"n": 1}), ("c2", "echo", {"n": 2}))
    elif gating == "approved":
        _, [approval] = _parked_world(world)
        record_approval(world.fresh().root(), approval, True)
        world.during = act
        calls = ()
    else:
        world.during = act
        calls = (("c1", "lookup", {"n": 1}),)
    stopped: str | None = None
    reported: list[str] = []
    world.text("Done.")
    try:
        if calls:
            say(world, *calls)
            world.queue.insert(0, world.queue.pop())
            response = world.runtime.send(world.root(), "Go")
        else:
            response = world.fresh().runtime.send(world.root(), "")
        reported = [p.id for p in response.pending_approvals]
    except HarnessError as error:
        stopped = "parked_elsewhere" if "parked_elsewhere" in str(error) else str(error.code)
    rows = world.fresh().root().thread().rows()
    pending = set(pending_approval_ids(rows))
    names = ("u1", "c2") if phase == "asked" else ("c1",)
    found = {
        name: [
            entry["result"]
            for row in rows
            if row.get("type") == "tool_result"
            for entry in row["tool_results"]
            if entry["tool_call_id"] == name
        ]
        for name in names
    }
    return {
        "stopped": stopped,
        "outcomes": found,
        "ran": [(name, args.get("n")) for name, args in world.ran_with if args.get("n") != 9],
        "reported_dead": [approval for approval in reported if approval not in pending],
        "sent": _sent_problems(world),
    }


def _parked_world(world: World) -> tuple[Session, list[str]]:
    from test_repeated_call_ids_in_a_step import park

    return park(world, ("c1", "echo", {"n": 1}))


PLACEMENT_CELLS = [
    (phase, gating, action)
    for phase in PLACEMENT_PHASES
    for gating in PLACEMENT_GATING
    for action in PLACEMENT_ACTIONS
    if _placement_expected(phase, gating, action) is not None
]


@pytest.mark.parametrize(("phase", "gating", "action"), PLACEMENT_CELLS)
def test_the_placement_matrix(phase: str, gating: str, action: str) -> None:
    assert _placement(phase, gating, action) == _placement_expected(phase, gating, action)


# -- THE ROUND-18 MATRIX ----------------------------------------------------------
#
# G-387 round 18: one cell per carried fix or proof of absence. Each cell runs
# its scenario at the real seam (``AgentRuntime.send``, ``record_approval``,
# ``thread().record``) and is read by the SAME invariants, from the requests
# the fake model was sent and the stored thread:
#
# - ``valid``: every request answers each call of each step once, in that
#   step's own result run (the round-17 rule);
# - ``ids``: no non-empty provider item id twice in one request, through the
#   OpenAI Responses, Chat Completions and Anthropic maps (G-418), in every
#   cell whose fake ids are unique per call;
# - ``ran``: what ran, against the cell's rule;
# - ``outcomes``: each call of each step the harness wrote has exactly one
#   stored outcome, once nothing waits on a person.


def _r18_observe(
    requests: list[Any], session: Session, ran: list[tuple[str, Any]]
) -> dict[str, Any]:
    from test_g418_duplicate_item_ids import duplicate_ids
    from test_review_r16_items import misplaced

    from prism_harness.plans.thread_facts import pending_approval_calls
    from prism_harness.resume_rows import call_results, owned_rows, step_calls

    rows = session.thread().rows()
    counts: list[int] = []
    if not pending_approval_calls(rows):
        for at, row in enumerate(rows):
            if row.get("harness") is True and step_calls(row):
                found = call_results(step_calls(row), owned_rows(rows, at))
                counts.extend(1 if i in found else 0 for i in range(len(step_calls(row))))
    return {
        "valid": all(misplaced(list(r.messages)) == [] for r in requests),
        "ids": [d for r in requests for d in duplicate_ids(r)],
        "ran": ran,
        "outcomes": counts,
    }


def _r18_world() -> Any:
    from test_review_r16_items import Both

    return Both()


def say(world: Any, *calls: tuple[str, str, dict[str, Any]]) -> None:
    from test_repeated_call_ids_in_a_step import say as queue

    queue(world, *calls)


def _r18_g418_copy() -> dict[str, Any]:
    from test_g418_duplicate_item_ids import exact_copy, parked

    session, runtime, requests, counts = parked("openai")
    approval = session.thread().rows()[1]["tool_approval_requests"][0]["approval_id"]
    record_approval(session, approval, True)
    runtime.send(session, "")
    session.thread().record([exact_copy(session)])
    runtime.send(session, "Next.")
    return _r18_observe(requests, session, [("echo", n) for n in range(counts.get("echo", 0))])


def _r18_a3() -> dict[str, Any]:
    world = _r18_world()
    calls = [LlmToolCall("x", "lookup", {"n": n}) for n in (1, 2)]
    a_step(world.root(), calls, asks=(), offered=("echo", "lookup"), prompt="Go")
    write(world.root(), assistant_row("Done.", []))
    world.root().thread().record(
        [
            {
                "type": "tool_result",
                "tool_results": [
                    {"tool_call_id": "x", "tool_name": "lookup", "args": {"n": 9}, "result": "r9"}
                ],
            }
        ]
    )
    world.text("Again.")
    world.fresh().runtime.send(world.root(), "Next.")
    return _r18_observe(world.requests, world.root(), world.ran_with)


def _r18_newer_approved() -> dict[str, Any]:
    world = _r18_world()

    def during() -> None:
        world.root().thread().record(
            [
                {
                    "type": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "h9", "name": "echo", "arguments": {"n": 9}}],
                    "tool_approval_requests": [{"approval_id": "apr_h9", "tool_call_id": "h9"}],
                }
            ]
        )
        record_approval(world.root(), "apr_h9", True)

    world.during = during
    say(world, ("c2", "lookup", {"n": 2}))
    world.text("Done.")
    try:
        world.runtime.send(world.root(), "Go")
    except HarnessError:
        pass
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    return _r18_observe(world.requests, world.root(), world.ran_with)


def _r18_mid_batch() -> dict[str, Any]:
    world = _r18_world()
    world.during = lambda: (
        world.root()
        .thread()
        .record(
            [
                {
                    "type": "tool_result",
                    "tool_results": [
                        {
                            "tool_call_id": "c3",
                            "tool_name": "lookup",
                            "args": {"n": 3},
                            "result": "F",
                        }
                    ],
                }
            ]
        )
    )
    say(world, ("c2", "lookup", {"n": 2}), ("c3", "lookup", {"n": 3}))
    world.text("Done.")
    world.runtime.send(world.root(), "Go")
    return _r18_observe(world.requests, world.root(), world.ran_with)


def _r18_concurrent_resume() -> dict[str, Any]:
    import threading

    from test_concurrent_supersede import other_worker

    world = _r18_world()

    def elsewhere() -> None:
        other = other_worker(world)
        other.text("Elsewhere.")
        try:
            other.runtime.send(other.root(), "")
        except HarnessError:
            pass

    def during() -> None:
        worker = threading.Thread(target=elsewhere)
        worker.start()
        worker.join(60)

    world.during = during
    say(world, ("c1", "echo", {"n": 1}), ("c2", "lookup", {"n": 2}))
    parked = world.runtime.send(world.root(), "Go")
    record_approval(world.root(), parked.pending_approvals[0].id, True)
    world.text("Done.")
    world.fresh().runtime.send(world.root(), "")
    return _r18_observe(world.requests, world.root(), world.ran_with)


def _r18_v054_upgrade() -> dict[str, Any]:
    import tempfile

    from test_r18_upgrade_from_0_5_4 import MODES, THREAD_V054, Tool, _session

    from prism_harness import AgentRuntime, LlmRequest
    from prism_harness.stores.file import FileSessionStore

    directory = tempfile.mkdtemp(prefix="prism-harness-r18-matrix-")
    session = _session(directory)
    FileSessionStore(directory).put(session.thread()._key, THREAD_V054)
    ran: list[tuple[str, Any]] = []
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="After.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=ModeRegistry(MODES),
        tools=ToolRegistry().register(Tool("echo", ran)).register(Tool("lookup", ran)),
        config={"provider": "openai", "model": "m"},
    )
    [approval] = pending_approval_ids(session.thread().rows())
    record_approval(session, approval, True)
    runtime.send(session, "")
    return _r18_observe(requests, session, ran)


def _r18_lease_lapsed() -> dict[str, Any]:
    from test_carry_forward_0_5_x import lease_world

    measured = lease_world("resume")
    return {
        "valid": measured["sent"] == [],
        "ids": [],
        "ran": [("echo", n) for n in range(measured["runs"])],
        "outcomes": [],
    }


#: Each cell: its scenario and what ran under the rule.
R18_CELLS: dict[str, tuple[Callable[[], dict[str, Any]], list[tuple[str, Any]] | None]] = {
    # G-418: an exact host copy after the decision; the call ran once.
    "g418_exact_copy": (_r18_g418_copy, [("echo", 0)]),
    # A3: a host result row after a step of two same-id calls, both carried out
    # in the turn that version 0.5.5 stored.
    "a3_one_assignment": (_r18_a3, []),
    # A17/A18: a newer step approved while the run's ungated call ran.
    "a17_a18_newer_decided": (_r18_newer_approved, [("lookup", {"n": 2}), ("echo", {"n": 9})]),
    # A19: a call answered while an earlier call of its batch ran.
    "a19_answered_mid_batch": (_r18_mid_batch, [("lookup", {"n": 2})]),
    # A10: a resume on another worker during a live batch.
    "a10_concurrent_resume": (_r18_concurrent_resume, [("lookup", {"n": 2}), ("echo", {"n": 1})]),
    # A21: a 0.5.4 worker died while its ungated call ran; the upgrade resumes.
    "a21_v054_upgrade": (_r18_v054_upgrade, [("echo", {"n": 1})]),
    # A1/G-414: the lease lapsed while the call ran; a second worker resumed.
    "a1_lease_lapsed": (_r18_lease_lapsed, [("echo", 0)]),
}


@pytest.mark.parametrize("cell", sorted(R18_CELLS))
def test_the_round_18_matrix(cell: str) -> None:
    scenario, ran = R18_CELLS[cell]
    seen = scenario()
    assert seen["valid"] is True
    if cell != "a3_one_assignment":  # its two calls share one id by design
        assert seen["ids"] == []
    if ran is not None:
        assert seen["ran"] == ran
    if cell == "a21_v054_upgrade":  # the call that may have run has none stored
        assert seen["outcomes"] == [1, 0]
        return
    assert all(count == 1 for count in seen["outcomes"]), seen["outcomes"]
