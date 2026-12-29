"""The plan steps a turn works for, and whether their plan still lets a call start.

A question a person is asked while a plan step is worked on is stored with that
step. When the plan is cancelled, replaced or gone, the calls the step asked for
and that did not start never run, whatever was decided about them. A plan that is
done stops none: its last step can report that it is finished while a call it
asked for still waits.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Protocol

from prism_harness.scope import as_scope
from prism_harness.stores.base import SessionStore

__all__ = [
    "ASKED_FOR_PLAN",
    "LIVE",
    "PLAN_CANCELLED",
    "PLAN_GONE",
    "advancing",
    "claimed_steps",
    "live_steps",
    "plan_key",
    "plan_steps_of",
    "plan_stopped",
    "plan_stopped_in",
    "read_steps",
    "resumed_steps",
    "standing_steps",
    "working_for",
    "works_for",
]

#: The key of an assistant row the harness wrote that names the plan steps its
#: questions were asked for: each one's session key, plan id and step id.
ASKED_FOR_PLAN = "harness_asked_for_plan"

#: What a call reads that did not start before its plan was cancelled.
PLAN_CANCELLED = "Not run: the plan this call was proposed under was cancelled."

#: What such a call reads when another plan, or none, stands in its plan's place.
PLAN_GONE = "Not run: the plan this call was proposed under is no longer active."

#: The statuses of a plan that is still worked on.
LIVE = ("proposed", "active", "waiting", "blocked")

PlanSteps = list[dict[str, str]]


class _Entry(Protocol):
    """A stored row, and whether the harness wrote it."""

    @property
    def message(self) -> dict[str, Any]: ...

    @property
    def harness(self) -> bool: ...


#: The step advance() claimed, for the one turn it runs next.
_CLAIMED: ContextVar[Sequence[dict[str, str]]] = ContextVar(
    "prism_harness_plan_claimed", default=()
)

#: The plan steps the turn running in this context works for; none for an ordinary turn.
_WORKS_FOR: ContextVar[Sequence[dict[str, str]]] = ContextVar(
    "prism_harness_plan_works_for", default=()
)


def plan_key(session_key: str) -> str:
    """Where the plan of a session is stored."""
    return f"{session_key}:plan"


@as_scope
def advancing(session_key: str, plan_id: str, step_id: str) -> Generator[None, None, None]:
    """The turn advance() runs for the step it claimed, and only that one."""
    token = _CLAIMED.set([{"session": session_key, "plan": plan_id, "step": step_id}])
    try:
        yield
    finally:
        _CLAIMED.reset(token)


def claimed_steps(session_key: str) -> PlanSteps:
    """The step advance() claimed on this session, for the turn that begins now."""
    return [step for step in _CLAIMED.get() if step["session"] == session_key]


@as_scope
def working_for(steps: PlanSteps) -> Generator[None, None, None]:
    """Everything asked, and every subagent started, in here is for these plan steps."""
    works, claimed = _WORKS_FOR.set(steps), _CLAIMED.set(())
    try:
        yield
    finally:
        _CLAIMED.reset(claimed)
        _WORKS_FOR.reset(works)


def works_for() -> PlanSteps:
    """The plan steps the turn running in this context works for."""
    return list(_WORKS_FOR.get())


def resumed_steps(rows: Sequence[Mapping[str, Any]]) -> PlanSteps:
    """The plan steps the newest question was asked for, for a turn that goes on
    without a new message. ``rows`` are as the thread reads them: one the
    application stored names none."""
    for row in reversed(rows):
        if row.get("type") == "user":
            return []
        if row.get("type") == "assistant" and row.get("tool_approval_requests"):
            return read_steps(row.get(ASKED_FOR_PLAN))
    return []


def live_steps(store: SessionStore, steps: PlanSteps) -> PlanSteps:
    """Those of ``steps`` whose plan is live."""
    return [step for step in steps if _status(store, step) in LIVE]


def standing_steps(store: SessionStore, steps: PlanSteps) -> PlanSteps:
    """Those of ``steps`` whose plan was neither cancelled nor replaced."""
    return [step for step in steps if plan_stopped_in(store, {ASKED_FOR_PLAN: [step]}) is None]


def plan_stopped(store: SessionStore, entry: _Entry) -> str | None:
    """What a call of this stored step reads that did not start, when the plan it
    was asked for was cancelled or replaced, or is gone; None when it may start.

    ``store`` is the durable store the plans are in. An error of it is raised: it
    neither starts a call nor ends one.
    """
    return plan_stopped_in(store, entry.message) if entry.harness else None


def plan_stopped_in(store: SessionStore, row: Mapping[str, Any]) -> str | None:
    """The same for a row that is known to be the harness's own."""
    if ASKED_FOR_PLAN not in row:
        return None
    steps = read_steps(row[ASKED_FOR_PLAN])
    if not steps:
        return PLAN_GONE
    for step in steps:
        status = _status(store, step)
        if status == "cancelled":
            return PLAN_CANCELLED
        if status != "done" and status not in LIVE:
            return PLAN_GONE
    return None


def plan_steps_of(entry: _Entry) -> PlanSteps:
    """The plan steps a stored step's questions were asked for, when the harness wrote it."""
    return read_steps(entry.message.get(ASKED_FOR_PLAN)) if entry.harness else []


def read_steps(value: object) -> PlanSteps:
    """Stored plan steps, without any that does not name its session, plan and step."""
    return [
        {"session": one["session"], "plan": one["plan"], "step": one["step"]}
        for one in (value if isinstance(value, list) else [])
        if isinstance(one, dict)
        and all(isinstance(one.get(key), str) for key in ("session", "plan", "step"))
    ]


def _status(store: SessionStore, step: Mapping[str, str]) -> object:
    """What the plan of this step is now; None when it is not the one stored."""
    stored = store.get(plan_key(step["session"]))
    plan = stored.get("plan") if isinstance(stored, dict) else None
    same = isinstance(plan, dict) and plan.get("id") == step["plan"]
    return plan.get("status") if same and isinstance(plan, dict) else None
