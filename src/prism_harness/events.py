"""What happened during a run, for anything that wants to watch."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "HarnessEvent",
    "HarnessEvents",
    "HarnessListener",
    "HeldToolsCancelled",
    "PendingToolSettled",
    "PlanUpdated",
    "RunAwaitingTool",
    "RunCancelRequested",
    "RunCancelled",
    "RunFailed",
    "RunFallbackSkipped",
    "RunFellBack",
    "RunFinished",
    "RunStarted",
    "ToolApprovalAsked",
    "ToolApproved",
    "ToolAutoAllowed",
    "ToolDenied",
]


@dataclass(frozen=True)
class RunStarted:
    type: str = field(default="run.started", init=False)
    run_id: str = ""
    session_key: str = ""
    mode: str = ""
    provider: str = ""
    model: str = ""
    #: The root of the tree this run belongs to; equal to ``run_id`` for a root.
    root_run_id: str = ""
    depth: int = 0
    at: str = ""
    #: The named agent this run spends as (G-321), or None in the legacy
    #: namespace -- where :meth:`HarnessEvents.to_dict` omits it, so a legacy
    #: event keeps its shape. Unrelated to agent-integrations' presence id.
    harness_agent: str | None = None


@dataclass(frozen=True)
class RunFinished:
    type: str = field(default="run.finished", init=False)
    run_id: str = ""
    session_key: str = ""
    finish_reason: str = ""
    #: NAMES only, in call order.
    tool_calls: tuple[str, ...] = ()
    steps: int = 0
    cost_usd: float | None = None
    at: str = ""
    #: The named agent this run spends as (G-321), or None in the legacy
    #: namespace -- where :meth:`HarnessEvents.to_dict` omits it, so a legacy
    #: event keeps its shape. Unrelated to agent-integrations' presence id.
    harness_agent: str | None = None


@dataclass(frozen=True)
class RunFailed:
    type: str = field(default="run.failed", init=False)
    run_id: str = ""
    session_key: str = ""
    #: Why it stopped: a budget reason, a cancellation, or a provider failure.
    failure: str = ""
    steps: int = 0
    at: str = ""
    #: The named agent this run spends as (G-321), or None in the legacy
    #: namespace -- where :meth:`HarnessEvents.to_dict` omits it, so a legacy
    #: event keeps its shape. Unrelated to agent-integrations' presence id.
    harness_agent: str | None = None


@dataclass(frozen=True)
class RunFellBack:
    """A step's call failed on an availability failure, and the step is being
    tried on the next binding the host listed (G-391.6).

    ``reason`` is ``rate_limited``, ``overloaded``, ``server_error``,
    ``connection`` or ``stalled``. A switch loses the provider's prompt
    cache: ``cache_lost`` says so. ``primary_may_still_bill`` is true only
    for ``stalled``. Bindings are ``{provider, model, account}``; never a
    credential. :meth:`HarnessEvents.to_dict` writes ``from_`` as ``from``.
    """

    type: str = field(default="run.fell_back", init=False)
    session_key: str = ""
    run_id: str = ""
    parent_run_id: str | None = None
    root_run_id: str = ""
    from_: dict[str, str | None] = field(default_factory=dict)
    to: dict[str, str | None] = field(default_factory=dict)
    reason: str = ""
    primary_may_still_bill: bool = False
    cache_lost: bool = True
    at: str = ""
    harness_agent: str | None = None


@dataclass(frozen=True)
class RunFallbackSkipped:
    """A listed fallback binding was passed over for a step (G-391.6):
    ``non_portable_content`` (the conversation carries a provider file id,
    and nothing is re-uploaded) or ``limit_exhausted`` (a window read for its
    account and provider is empty and not yet reset)."""

    type: str = field(default="run.fallback_skipped", init=False)
    session_key: str = ""
    run_id: str = ""
    parent_run_id: str | None = None
    root_run_id: str = ""
    binding: dict[str, str | None] = field(default_factory=dict)
    reason: str = ""
    at: str = ""
    harness_agent: str | None = None


@dataclass(frozen=True)
class RunCancelRequested:
    """A person asked a run to stop (G-285), emitted once, by the process that
    wrote the durable flag, BEFORE :class:`RunCancelled`. ``state`` is
    ``running`` (the run stops at its next check), ``parked`` (it was
    waiting on a person and is settled now, with :class:`RunCancelled` right
    after it), ``awaiting_tool`` (it waited on tools that outlast its turn:
    its pending calls are settled and it never resumes, G-391.6) or
    ``ended_holding`` (it had already ended, failed or completed, while its
    step was held: its held tools are cancelled, closed by
    :class:`HeldToolsCancelled`, never :class:`RunCancelled`)."""

    type: str = field(default="run.cancel_requested", init=False)
    run_id: str = ""
    session_key: str = ""
    parent_run_id: str | None = None
    root_run_id: str | None = None
    #: The named agent this run spends as (G-321), or None in the legacy
    #: namespace, where :meth:`HarnessEvents.to_dict` omits it.
    harness_agent: str | None = None
    state: str = "running"
    at: str = ""


@dataclass(frozen=True)
class RunCancelled:
    """A run ended because a person cancelled it, or the run tree it began in
    (G-285). Emitted INSTEAD of ``run.finished`` or ``run.failed``, never
    beside them."""

    type: str = field(default="run.cancelled", init=False)
    run_id: str = ""
    session_key: str = ""
    parent_run_id: str | None = None
    root_run_id: str | None = None
    #: As on :class:`RunCancelRequested`.
    harness_agent: str | None = None
    at: str = ""


@dataclass(frozen=True)
class HeldToolsCancelled:
    """The pending calls a run held were cancelled after the run had already
    ended, failed or completed (G-391.6): what was cancelled is the held
    tools, NOT the run, which keeps the status it ended with. Closes the pair
    its :class:`RunCancelRequested` (state ``ended_holding``) opened. Never
    :class:`RunCancelled`, which replaces a run's end, and this run's end was
    already announced. Emitted once the calls are settled, with the ids of
    those still pending (each the provider's tool call id)."""

    type: str = field(default="run.held_tools_cancelled", init=False)
    session_key: str = ""
    run_id: str = ""
    parent_run_id: str | None = None
    root_run_id: str | None = None
    harness_agent: str | None = None
    #: The reference's turn id; this port has none, so always None.
    turn_id: str | None = None
    tool_call_ids: tuple[str, ...] = ()
    at: str = ""


@dataclass(frozen=True)
class PendingToolSettled:
    """A held call of a run waiting on tools that outlast its turn settled,
    and its result is now recorded: one event per call, once the step that
    held it is recorded and every durable decision about it is made (the
    run's end included). ``status`` is ``done``, ``expired`` or
    ``cancelled``.

    Its place among the run events is the same in every port: after
    ``run.cancel_requested``, before ``run.cancelled`` or
    ``run.held_tools_cancelled`` when a cancel settled it, and before the
    resumed turn's own events.

    ``completed_by`` is WHO COMPLETED THE CALL, a trust property: the actor
    the host names on the completing call (``actor`` on
    :meth:`~prism_harness.AgentRuntime.complete_tool` and
    :meth:`~prism_harness.AgentRuntime.expire_pending_tools`), otherwise
    ``host``, as for a completion after the deadline and calls a cancel
    settled. Never a value the model, the tool's output, the job or the turn
    that went pending asserted."""

    type: str = field(default="run.pending_tool_settled", init=False)
    session_key: str = ""
    run_id: str = ""
    parent_run_id: str | None = None
    root_run_id: str | None = None
    harness_agent: str | None = None
    #: The reference's turn id; this port has none, so always None.
    turn_id: str | None = None
    #: The provider's id for the call, or None when it had none.
    tool_call_id: str | None = None
    tool_name: str = ""
    status: str = ""
    completed_by: str = "host"
    at: str = ""


@dataclass(frozen=True)
class RunAwaitingTool:
    """A run parked on tools that outlast its turn (G-391.6 A). The session
    takes no new message until each call completes or reaches its deadline.
    Never a capability, never a hash: call ids and the earliest deadline."""

    type: str = field(default="run.awaiting_tool", init=False)
    session_key: str = ""
    run_id: str = ""
    parent_run_id: str | None = None
    root_run_id: str = ""
    tool_call_ids: tuple[str, ...] = ()
    #: The earliest deadline of the held calls, unix seconds.
    deadline_at: int = 0
    at: str = ""
    harness_agent: str | None = None


@dataclass(frozen=True)
class PlanUpdated:
    """A plan was written (G-360): drafted, decided, settled, answered, resumed,
    cancelled or swept, inside a run or outside one.

    COUNTS AND IDS ONLY, and a fixed size. A client that sees a new revision
    fetches the plan from the host (``runtime.plan(session).current()``). No
    title, instruction, note, question or answer travels here. ``run_id`` is the
    run that made the write, or '' for a host call made outside a run.
    """

    type: str = field(default="plan.updated", init=False)
    run_id: str = ""
    session_key: str = ""
    plan_id: str = ""
    revision: int = 0
    status: str = ""
    holding_approval_id: str | None = None
    #: ``{total, todo, running, held, waiting, done, failed, skipped}``.
    counts: dict[str, int] = field(default_factory=dict)
    harness_agent: str | None = None


@dataclass(frozen=True)
class _ToolDecision:
    """One decision about a call to a tool that needs approval (G-326).

    Carries the arguments' DIGEST, never the arguments or the result: the
    sha256 of their RFC 8785 canonical JSON, identical in every language.
    ``policy_revision`` is the host policy's revision when the decision was made.
    """

    run_id: str = ""
    session_key: str = ""
    policy_revision: str = ""
    server: str | None = None
    tool: str = ""
    args_digest: str = ""
    #: ``policy`` or ``person``.
    decided_by: str = ""
    harness_agent: str | None = None


@dataclass(frozen=True)
class ToolAutoAllowed(_ToolDecision):
    """The host policy let the call run without asking."""

    type: str = field(default="tool_auto_allowed", init=False)


@dataclass(frozen=True)
class ToolApprovalAsked(_ToolDecision):
    """The call is waiting on a person."""

    type: str = field(default="tool_approval_asked", init=False)


@dataclass(frozen=True)
class ToolApproved(_ToolDecision):
    """A person approved the call; it runs now."""

    type: str = field(default="tool_approved", init=False)


@dataclass(frozen=True)
class ToolDenied(_ToolDecision):
    """Not run: denied or unanswered (``person``), or revoked before it began (``policy``)."""

    type: str = field(default="tool_denied", init=False)


@dataclass(frozen=True)
class ToolApprovalExpired(_ToolDecision):
    """Not run: the approval was stored by 0.5.2 or earlier without a marker, on
    a call stored as no arguments, which cannot be told apart from a garbled
    call. The model is told to call again. ``args_digest`` is of no arguments.
    """

    type: str = field(default="tool_approval_expired", init=False)


@dataclass(frozen=True)
class PlanBudgetExhausted:
    """A plan stopped because its shared budget is spent (G-366). Emitted once,
    when advance() blocks the plan for it; resume() refuses such a plan. Counts
    only; no plan text."""

    type: str = field(default="plan.budget_exhausted", init=False)
    session_key: str = ""
    plan_id: str = ""
    #: Always ``plan_budget_exhausted``, the code all three languages use.
    code: str = "plan_budget_exhausted"
    #: Which limit: ``steps``, ``cost`` or ``cost_unmetered``.
    limit: str = ""
    steps: int = 0
    cost_usd: float = 0.0
    harness_agent: str | None = None


HarnessEvent = (
    RunStarted
    | RunFinished
    | RunFailed
    | RunCancelRequested
    | RunCancelled
    | ToolAutoAllowed
    | ToolApprovalAsked
    | ToolApproved
    | ToolDenied
    | ToolApprovalExpired
    | PlanUpdated
    | PlanBudgetExhausted
    | RunFellBack
    | RunFallbackSkipped
    | RunAwaitingTool
    | HeldToolsCancelled
    | PendingToolSettled
)
HarnessListener = Callable[[HarnessEvent], None]


class HarnessEvents:
    """A plain listener list rather than an event bus: this package has no
    framework to hang one off, and a consumer that wants queues or broadcasting
    already has somewhere better to put them. The point is that the harness
    EMITS at the right moments, not that it owns the delivery mechanism.

    NO PROMPTS, NO TOOL ARGUMENTS, and that boundary is the same one
    ``Session.complete_run()`` holds: tool NAMES are what an operator needs to
    audit a guardrail and are not PII, while arguments are --
    ``prism-opentelemetry`` already carries those behind an opt-in capture gate
    with a length cap, and emitting them here ungated would quietly undo that
    decision for anyone who installed both.
    """

    def __init__(self) -> None:
        self._listeners: list[HarnessListener] = []

    def listen(self, listener: HarnessListener) -> Callable[[], None]:
        """Returns an unsubscribe callable, so a caller can stop listening."""
        self._listeners.append(listener)

        def stop() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return stop

    def emit(self, event: HarnessEvent) -> None:
        """Deliver an event to every listener.

        A RAISING LISTENER MUST NOT BREAK THE RUN. Telemetry that takes down the
        thing it observes is worse than no telemetry, and a listener is by
        definition somebody else's code. Failures are collected and warned about
        after every listener has had its turn, each by its CLASS NAME only (G-387
        round 12): a listener's own text is never read, so neither what it says
        nor a ``__str__`` that raises can reach the warning or break the emit.
        """
        # Imported here: failures reads the plan modules, which import events.
        from prism_harness.failures import class_label

        failures: list[BaseException] = []

        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as error:  # noqa: BLE001 - a listener is someone else's code
                failures.append(error)

        for failure in failures:
            warnings.warn(
                "A prism-harness event listener raised while handling "
                f"[{event.type}]: {class_label(failure)}",
                stacklevel=2,
            )

    @staticmethod
    def to_dict(event: HarnessEvent) -> dict[str, Any]:
        """For a consumer that wants to persist or forward the event as data."""
        data = {"type": event.type, **asdict(event)}
        if "from_" in data:
            # ``from`` is a Python keyword; the wire name is the reference's.
            moved = {("from" if key == "from_" else key): value for key, value in data.items()}
            data = moved
        if isinstance(event, (RunAwaitingTool, HeldToolsCancelled)):
            data["tool_call_ids"] = list(event.tool_call_ids)
        if isinstance(event, _ToolDecision):
            return data
        if data.get("harness_agent") is None:
            data.pop("harness_agent", None)
        return data
