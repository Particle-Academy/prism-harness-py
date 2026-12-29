"""Turns a declared Subagent into a tool the parent run can call."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from prism_harness.blank_text import is_empty
from prism_harness.errors import HarnessError
from prism_harness.events import RunFailed
from prism_harness.failures import harness_code, named
from prism_harness.harness import PrismHarness
from prism_harness.modes import AgentMode
from prism_harness.run_starts import BLANK_CODEPOINTS, REASONS, StartRefused, is_blank
from prism_harness.runtime import (
    FAILURES_TOLD,
    AgentRuntime,
    current_turn_run,
    current_turn_run_id,
)
from prism_harness.session import Session
from prism_harness.subagents import MAX_DEPTH, ChildBinding, RunBudget, RunContext, Subagent
from prism_harness.tools import HarnessTool

__all__ = ["BLANK_CODEPOINTS", "SubagentResult", "SubagentRunner", "SubagentTool", "is_blank"]

#: The outcomes a refusal may be framed with; anything else is ``failed``.
OUTCOMES = frozenset({"denied", "cancelled", "exhausted"})

#: What the parent model is told when a committed child stopped early, chosen
#: by the stop's code: never the host's cancel reason or any other text.
STOPS = {
    "cancelled": "its run was cancelled",
    "steps": "step budget exhausted",
    "cost": "cost budget exhausted",
    "cost_unenforceable": "cost budget cannot be enforced",
    "time": "time budget exhausted",
}

#: The child agent's own spend ceiling, stopped while it ran.
CEILINGS = {
    "agent_spend_ceiling_exceeded": "its agent's spend ceiling is spent",
    "budget_unpriced": "its agent's spend cannot be metered",
}


@dataclass(frozen=True)
class SubagentResult:
    subagent: str
    run_id: str
    parent_run_id: str
    #: completed / exhausted / cancelled / denied / failed.
    outcome: str
    text: str

    def to_tool_result(self) -> str:
        """What to hand back to the model as the tool's result."""
        return self.text


class SubagentTool:
    """A subagent, dressed as a tool the parent can call."""

    def __init__(
        self,
        runner: SubagentRunner,
        subagent: Subagent,
        parent: Session,
        context: RunContext,
        parent_run_id: str,
    ) -> None:
        self._runner = runner
        self._subagent = subagent
        self._parent = parent
        self._context = context
        self._parent_run_id = parent_run_id

    @property
    def name(self) -> str:
        return self._subagent.name

    def handle(self, args: dict[str, Any]) -> str:
        if self._parent.agent is not None and any(key != "task" for key in args):
            raise HarnessError.run_not_permitted(
                "Named subagent input may contain only task. Identity changes require an explicit host-owned delegation binding."
            )
        task = args.get("task")
        if not isinstance(task, str) or is_empty(task):
            return f"The [{self._subagent.name}] subagent did not start: its task has to be text."

        # The host context's narrowing runs inside the framing: a context
        # whose ledger or budget raises comes back as a framed failure naming
        # the exception's class, never its message. The tool refuses nothing
        # itself: the context the host wired it with is handed to the start
        # gate, which reads its stops (cancelled, time, steps, cost) with every
        # other fact of the start (G-387).
        try:
            context = within_turn(self._context, current_turn_run(self._parent.key()))
        except Exception as error:  # noqa: BLE001 - framed, not propagated
            return _refused(
                self._subagent.name, "run_none", self._parent_run_id, "failed", named(error)
            ).to_tool_result()
        return self._runner._start(
            self._subagent,
            self._parent,
            context,
            self._parent_run_id,
            task,
            (self._context,),
        ).to_tool_result()


class SubagentRunner:
    """The parent is mid-run and holding its own session lock when this executes.
    Everything here is arranged so that fact stays harmless:

    - the child resolves its OWN session address, so it takes a different lock;
    - the child's authority comes from its declared mode, never the parent's;
    - the child's budget is drawn from the tree's remaining allowance;
    - EVERY way the child can end returns a framed result rather than raising,
      because the parent is a legitimate audience for "that did not work" and
      tearing down the parent run would discard work it had already done.
    """

    def __init__(self, harness: PrismHarness, runtime: AgentRuntime) -> None:
        self._harness = harness
        self._runtime = runtime

    def tool(
        self, subagent: Subagent, parent: Session, context: RunContext, parent_run_id: str
    ) -> HarnessTool:
        return SubagentTool(self, subagent, parent, context, parent_run_id)

    def run(
        self,
        subagent: Subagent,
        parent: Session,
        context: RunContext,
        parent_run_id: str,
        task: str,
    ) -> SubagentResult:
        return self._start(subagent, parent, context, parent_run_id, task, ())

    def _start(
        self,
        subagent: Subagent,
        parent: Session,
        context: RunContext,
        parent_run_id: str,
        task: object,
        hosts: tuple[RunContext, ...],
    ) -> SubagentResult:
        """A runner start. Every stop is decided ONCE, by the start gate the
        runtime asks before it writes anything (G-387): the task (not text, or
        blank), depth, a cancel, time, steps or cost of this context or of any
        host context in ``hosts``, a child a turn is running on or a person can
        still answer, and the tree. A refused start writes nothing, and comes
        back framed with the gate's outcome and a harness-written reason.

        Every way the start can end is framed inside here, with text the
        harness wrote and chose by code (G-387): the gate's reasons, a fixed
        sentence per stop, and for anything else the exception's class and
        harness code. Never an exception's message, a host's cancel reason or
        a code the harness does not raise: the result is read by a model."""
        run_id = f"run_{secrets.token_hex(6)}"
        child: Session | None = None
        calls = context.ledger.calls
        run_before: Any = _NOT_READ
        told: set[str] = set()
        token = FAILURES_TOLD.set(told)
        try:
            child = self._child(subagent, parent)
            run_before = child.run()
            return self._run(subagent, parent, child, context, parent_run_id, task, hosts, run_id)
        except Exception as error:  # noqa: BLE001 - framed, not propagated
            # Tearing down the parent run would discard work it has already
            # done, and "that subagent failed" is something the parent can act
            # on. The error itself is on the child's run and its RunFailed event,
            # and on an event of that kind when the run did not begin. A start that is
            # undone leaves no run of this call, and its failure is told already.
            outcome, reason = _framed(error)
            if (
                outcome == "failed"
                and child is not None
                and child.key() not in told
                and _did_not_begin(child, run_before)
            ):
                self._runtime._emit(
                    RunFailed(
                        run_id=run_id,
                        session_key=child.key(),
                        failure=reason,
                        steps=context.ledger.steps,
                        at=datetime.now(timezone.utc).isoformat(),
                    )
                )
            if outcome == "failed" and context.ledger.calls > calls:
                # Never "did not run": what it called may have had its effect.
                return SubagentResult(
                    subagent=subagent.name,
                    run_id=run_id,
                    parent_run_id=parent_run_id,
                    outcome="failed",
                    text=f"The [{subagent.name}] subagent failed. Calls it made may have run.",
                )
            if isinstance(error, StartRefused) and context.ledger.calls > calls:
                # Stopped while it carried out the answers to its earlier questions.
                return SubagentResult(
                    subagent=subagent.name,
                    run_id=run_id,
                    parent_run_id=parent_run_id,
                    outcome=outcome,
                    text=(
                        f"The [{subagent.name}] subagent did not start its task: {reason}. "
                        "Calls it made may have run."
                    ),
                )
            return _refused(subagent.name, run_id, parent_run_id, outcome, reason)
        finally:
            FAILURES_TOLD.reset(token)

    def _child(self, subagent: Subagent, parent: Session) -> Session:
        # The agent was checked against the parent mode's `agents` when that mode
        # resolved: a child only ever runs as an agent its parent declared.
        agent = subagent.agent if subagent.agent is not None else parent.agent
        return self._harness._pending(parent.participant, agent, parent.actor).session(
            subagent.scope_under(parent.scope)
        )

    def _run(
        self,
        subagent: Subagent,
        parent: Session,
        child: Session,
        context: RunContext,
        parent_run_id: str,
        task: object,
        hosts: tuple[RunContext, ...],
        run_id: str,
    ) -> SubagentResult:
        child_agent = subagent.agent if subagent.agent is not None else parent.agent
        same_agent = child_agent == parent.agent
        parent_mode = self._parent_mode(parent)
        # The child's provider and model come from declarations, never from a
        # write onto the child's session: that slot belongs to the runner's
        # address, and a copied override there would outlive this call.
        # Marked as the runner's own: only this context saves the child's
        # binding. Marked with the ACTIVE turn on the parent session, never the
        # run id this tool was built with nor one a caller passes: the child
        # joins that turn's run tree only once the runtime has verified it is
        # live and its ledger is this context's (G-381). It carries what the
        # start is for (the raw task, the child's mode, the host contexts),
        # which the start gate reads; nothing is written for the child here.
        child_context = self._runtime._starting_child(
            context.for_child(subagent, parent_run_id).with_binding(
                ChildBinding(
                    session_provider=parent.provider() if subagent.inherit_session_model else None,
                    session_model=parent.model() if subagent.inherit_session_model else None,
                    declared_provider=subagent.provider,
                    declared_model=subagent.model,
                    parent_mode_provider=parent_mode.provider
                    if same_agent and parent_mode
                    else None,
                    parent_mode_model=parent_mode.model if same_agent and parent_mode else None,
                )
            ),
            current_turn_run_id(parent.key()),
            parent.key(),
            {"task": task, "mode": subagent.mode, "hosts": hosts},
        )

        response = self._runtime.send(
            child, task if isinstance(task, str) else "", context=child_context
        )

        if response.stopped_because is None:
            return SubagentResult(
                subagent=subagent.name,
                run_id=response.run_id,
                parent_run_id=parent_run_id,
                outcome="completed",
                text=response.text,
            )

        # Chosen by the stop's code: ``stopped_because`` carries a host's
        # cancel reason, which is the host's and never the model's.
        stopped = STOPS.get(str(response.stopped_code), "it was stopped")
        return SubagentResult(
            subagent=subagent.name,
            run_id=response.run_id,
            parent_run_id=parent_run_id,
            outcome="exhausted",
            text=(
                f"The [{subagent.name}] subagent stopped early: {stopped}. "
                f"Partial answer: {response.text}"
            ),
        )

    def _parent_mode(self, parent: Session) -> AgentMode | None:
        """The parent's mode, for the binding its child falls back to.

        Inside a run the parent's mode has already resolved. A runner driven
        directly, for a parent whose mode is not configured, has no parent mode
        to fall back to -- and that is all this tolerates: a MALFORMED mode
        still raises.
        """
        try:
            return self._runtime.mode_for(parent)
        except HarnessError as error:
            if harness_code(error) == "mode_not_configured":
                return None
            raise


def within_turn(host: RunContext, turn: RunContext | None) -> RunContext:
    """The run context a subagent tool's child is started under (G-366).

    Inside a turn, the TURN's: its ledger, so the child's spend lands where the
    turn is measured, a shared plan budget included, and its budget narrowed by
    the context the host built the tool with. The host's context can only
    narrow: what it has left is counted from the turn's spend so far, and no
    limit is ever raised past the turn's. Outside a turn (the runner driven
    directly), the host's context, unchanged.
    """
    if turn is None or host is turn:
        return host
    own, spent, ledger = turn.budget, host.ledger, turn.ledger
    # What the host's context has left, by its own ledger (the turn's, when the
    # host handed the turn's context in).
    steps_left = host.budget.max_steps - spent.steps
    cost_left = spent.remaining_cost(host.budget)
    limit = host.budget.max_seconds
    # A limit that is a part of a second is not cut to a whole number.
    seconds_left = (
        spent.remaining_seconds(host.budget)
        if limit is None or limit == int(limit)
        else max(0.0, limit - spent.elapsed_seconds())
    )
    budget = RunBudget(
        max_steps=min(own.max_steps, ledger.steps + max(0, steps_left)),
        max_cost_usd=_lower(
            own.max_cost_usd, None if cost_left is None else ledger.cost_usd + cost_left
        ),
        max_seconds=_lower(
            own.max_seconds,
            None if seconds_left is None else int(ledger.elapsed_seconds()) + seconds_left,
        ),
        max_output_tokens_per_call=_lower_int(
            own.max_output_tokens_per_call, host.budget.max_output_tokens_per_call
        ),
    )
    return replace(turn, budget=budget, depth=max(turn.depth, host.depth))


def _lower(a: float | None, b: float | None) -> float | None:
    return b if a is None else a if b is None else min(a, b)


def _lower_int(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else min(a, b)


def _framed(error: BaseException) -> tuple[str, str]:
    """The outcome and reason a start that raised is framed with, from fixed
    sets only. Every attribute is read once, guarded: one that raises, or
    holds anything but a value the harness itself writes, frames ``failed``."""
    if isinstance(error, StartRefused):
        try:
            refusal, outcome = error.refusal, error.outcome
        except Exception:  # noqa: BLE001 - a forged refusal fails closed
            return "failed", named(error)
        reason = (
            REASONS[refusal] if type(refusal) is str and refusal in REASONS else "it was refused"
        )
        return (
            outcome if type(outcome) is str and outcome in OUTCOMES else "failed",
            reason.format(depth=MAX_DEPTH),
        )
    code = harness_code(error)
    if code is not None and code in CEILINGS:
        # Its agent's ceiling ran out while it ran: a gate on the tree, not
        # the child's failure, and only that agent stops.
        return "exhausted", CEILINGS[code]
    return "failed", named(error, code)


_NOT_READ = object()


def _did_not_begin(child: Session, run_before: Any) -> bool:
    """Whether the child has no run of this call. So it is, too, when that cannot be read."""
    try:
        return run_before is _NOT_READ or child.run() == run_before
    except Exception:  # noqa: BLE001 - the error that ended the child is the one told
        return True


def _refused(
    subagent: str, run_id: str, parent_run_id: str, outcome: str, reason: str
) -> SubagentResult:
    return SubagentResult(
        subagent=subagent,
        run_id=run_id,
        parent_run_id=parent_run_id,
        outcome=outcome,
        text=f"The [{subagent}] subagent did not run: {reason}.",
    )
