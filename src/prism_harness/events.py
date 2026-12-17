"""What happened during a run, for anything that wants to watch."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "CacheMarksDropped",
    "HarnessEvent",
    "HarnessEvents",
    "HarnessListener",
    "PlanUpdated",
    "ProviderCacheMarksDropped",
    "RunFailed",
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


@dataclass(frozen=True)
class CacheMarksDropped:
    """The harness left out one or both of its OWN cache breakpoints for a run,
    so the request stays within the provider's rules instead of being refused.
    Emitted once per run that drops at least one, when the run's layout is laid
    out, and never for a run that drops none. A host's own marks are never
    dropped, so they never appear here.

    CODES ONLY, never prompt text. Each entry of ``dropped`` is
    ``{mark, reason}``: ``mark`` is ``system`` (the breakpoint on the first
    system block) or ``conversation`` (the moving mark); ``reason`` is
    ``budget`` (the host's marks fill the provider's limit), ``ttl_order`` (a
    longer TTL would follow a shorter one), ``host_automatic`` (the host already
    set the moving mark) or ``verified_budget`` (the built request still held
    more than the limit). The same list the request's ``layout["dropped"]``
    carries.
    """

    type: str = field(default="cache.marks_dropped", init=False)
    session_key: str = ""
    run_id: str = ""
    provider: str = ""
    model: str = ""
    dropped: list[dict[str, str]] = field(default_factory=list)
    harness_agent: str | None = None


@dataclass(frozen=True)
class ProviderCacheMarksDropped:
    """Prism core left cache marks out of a request it was about to send for a
    run: marks in tool output, which are data and never a breakpoint, and
    Anthropic breakpoints its budget gave up. Core's report, passed on as it is.
    Codes only, never prompt text or tool output.

    Emitted once per core report, so once per request that dropped anything,
    and never with an empty list. A model client built on prism-ai-core passes
    :attr:`LlmRequest.on_cache_marks_dropped` to the pending request's
    ``with_on_cache_marks_dropped()``; a client that does not, emits nothing.

    ``marks`` is core's ``to_dict()`` of each mark, in core's order:
    ``{origin: tool_output, reason, type, id, step}`` for a mark removed from a
    tool result (``type`` is the result block's type, ``id`` its tool call id),
    or ``{origin: derived|automatic, location, reason, step}`` for a breakpoint
    the budget dropped. ``step`` is the request the marks were dropped from
    within the provider call: 0 for its first request; the event's ``step`` is
    the lowest of its marks'.

    CODES ONLY: a code is letters, digits and ``_ . : -``, 1 to 128 of them.
    A ``type``, ``id`` or ``location`` that is not one is None, and a mark
    whose ``origin`` or ``reason`` is not one is left out.

    OBSERVATION ONLY: a listener that raises is warned about like any other,
    and the request is still sent.
    """

    type: str = field(default="provider.cache_marks_dropped", init=False)
    run_id: str = ""
    session_key: str = ""
    provider: str = ""
    model: str = ""
    step: int = 0
    marks: list[dict[str, Any]] = field(default_factory=list)
    harness_agent: str | None = None


HarnessEvent = (
    RunStarted
    | RunFinished
    | RunFailed
    | ToolAutoAllowed
    | ToolApprovalAsked
    | ToolApproved
    | ToolDenied
    | ToolApprovalExpired
    | PlanUpdated
    | PlanBudgetExhausted
    | CacheMarksDropped
    | ProviderCacheMarksDropped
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
            # Warnings turned into errors must not break the run either: the
            # emit that warns may be inside a request that is about to be sent.
            try:
                warnings.warn(
                    "A prism-harness event listener raised while handling "
                    f"[{event.type}]: {class_label(failure)}",
                    stacklevel=2,
                )
            except Exception:  # noqa: BLE001, S110 - the warning was the report
                pass

    @staticmethod
    def to_dict(event: HarnessEvent) -> dict[str, Any]:
        """For a consumer that wants to persist or forward the event as data."""
        data = {"type": event.type, **asdict(event)}
        if isinstance(event, _ToolDecision):
            return data
        if data.get("harness_agent") is None:
            data.pop("harness_agent", None)
        return data
