"""The loop: prompt in, turns out, everything recorded."""

from __future__ import annotations

import functools
import json
import logging
import math
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypedDict, TypeVar

from prism_harness.address import validate_agent
from prism_harness.attachments import admit_attachments
from prism_harness.errors import HarnessError
from prism_harness.events import (
    HarnessEvent,
    HarnessEvents,
    HeldToolsCancelled,
    PendingToolSettled,
    RunAwaitingTool,
    RunCancelled,
    RunCancelRequested,
    RunFailed,
    RunFinished,
    RunStarted,
    ToolApprovalAsked,
    ToolApprovalExpired,
    ToolApproved,
    ToolAutoAllowed,
    ToolDenied,
)
from prism_harness.failures import class_label, failure_of, harness_code
from prism_harness.fallback import (
    ANSWERED_BY,
    MAX_BACKOFF_MS,
    FallbackBinding,
    FallbackPlan,
    FallbackTimer,
    LimitWindows,
    assert_priced,
    default_timer,
    narrowed,
    portable_for,
)
from prism_harness.modes import AgentMode, ModeRegistry
from prism_harness.pending_tools import (
    CANCELLED_TEXT,
    EXPIRED_TEXT,
    MARKER,
    NOT_HERE,
    RUN_CANCELLED,
    CompleteOutcome,
    PendingTool,
    call_for,
    calls_of,
    deadline_of,
    mint,
    refusal_of,
    well_formed,
)
from prism_harness.pending_tools import view as pending_view
from prism_harness.plain import (
    DECISION,
    TOOL_CALL,
    TOOL_RESULT,
    agrees,
    checked_form,
    entry_form,
    exact_text,
    stored_form,
)
from prism_harness.plans import budget as plan_budget
from prism_harness.plans.refusal import PlanRefused
from prism_harness.plans.service import Plans
from prism_harness.run_budgets import allowance, fail_closed, steps_used
from prism_harness.run_starts import StartRefused, gate
from prism_harness.run_trees import RunTrees, kept_refs, saved_refs, tree_cancelled
from prism_harness.session import (
    CHILD_TURN_LIVE,
    CancelOutcome,
    Session,
    _ResumeMovedOn,
    outside_any_start,
    renew_turn_leases,
)
from prism_harness.structured import schema_name, schema_problems
from prism_harness.subagents import (
    CANCELLED,
    MAX_DEPTH,
    ChildBinding,
    RunBudget,
    RunContext,
    binding_route,
)
from prism_harness.tasks import TaskCompletionTool
from prism_harness.thread import Thread, ThreadMessage, _record_in_run, _without_copied_rows
from prism_harness.thread_rows import (
    ARGUMENTS_AS_SENT,
    EVERY_CALL_UNSUPPLIED,
    INTERRUPTED_RESULT,
    NOT_STARTED_RESULT,
    NOT_THE_APPROVED_CALL,
    REPEATED_CALL_ID,
    START_DENIED,
    SUPERSEDED,
    SUPERSEDED_RESULT,
    UNUSABLE_ARGUMENTS_RECORD,
    ToolCallInput,
    ambiguous_calls,
    answering_step,
    approval_run_steps,
    approval_tool_scope,
    as_ran,
    as_stored_call,
    assistant_row,
    binds,
    call_results,
    carried_agent_spend,
    decided_unresolved_ids,
    ended_by_start_row,
    first_decisions,
    last_tool_step,
    new_results,
    owned_rows,
    paired_requests,
    park_record_contradicts,
    paused_approval_row,
    pending_approval_ids,
    placed_view,
    repeats_call_ids,
    replaced_earlier_steps,
    replaced_step_row,
    requested_step,
    standing_decisions,
    started_calls,
    started_row,
    step_calls,
    step_requests,
    step_rows,
    step_superseded,
    thread_view,
    tool_result_entry,
    tool_result_row,
    unsupplied_at_park,
    unusable_stored_calls,
)
from prism_harness.tool_arguments import usable_arguments
from prism_harness.tool_policy import ToolPolicy, args_digest, tool_declaration
from prism_harness.tools import HarnessTool, ToolAuthorizer, ToolRegistry

if TYPE_CHECKING:  # pragma: no cover - typing only
    from prism_harness.plans.handle import PlanHandle
    from prism_harness.plans.tools import PlanTool

__all__ = [
    "AgentResponse",
    "AgentRuntime",
    "LlmClient",
    "LlmRequest",
    "LlmResponse",
    "LlmToolCall",
    "PendingApproval",
    "StructuredAgentResponse",
    "record_approval",
]


@dataclass(frozen=True)
class LlmToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    #: The ids a provider keys the call's result and reasoning by, when they
    #: differ from ``id``. OpenAI's Responses API answers a ``function_call`` by
    #: its ``call_id``, and replays the reasoning item it came from by id.
    #: Recorded on the call, as prism's ToolCall stores them.
    result_id: str | None = None
    reasoning_id: str | None = None
    reasoning_summary: list[Any] | None = None


@dataclass(frozen=True)
class LlmRequest:
    """What the runtime needs from a model, and NOTHING MORE.

    An INTERFACE rather than a dependency on ``prism-ai-core``. The loop below --
    steps, budgets, approvals, thread recording, events -- is the part worth
    porting, and none of it needs to know how a request reaches a provider.
    Keeping the seam here also means this package stays at zero dependencies and
    a consumer can drive it with ``prism-ai-core``, their own client, or a fake.

    The reference couples these because Prism is already a dependency there.
    """

    system_prompt: str
    #: The conversation so far, serialised -- oldest first.
    messages: list[dict[str, Any]]
    tools: list[HarnessTool]
    provider: str
    model: str
    #: The mode's ``provider_options``, unchanged. A client passes them to its
    #: provider call; the harness does not interpret them.
    provider_options: dict[str, Any] = field(default_factory=dict)
    #: The JSON Schema a structured turn asks the answer to satisfy.
    #:
    #: None on an ordinary turn. A client passes it to its provider's structured
    #: mode (for prism-ai-core, ``Prism.structured().with_schema()``) and returns
    #: what it parsed as ``structured``; the harness checks that against this
    #: same schema before the caller sees it.
    schema: dict[str, Any] | None = None

    @property
    def max_output_tokens(self) -> int | None:
        """Optional provider ceiling; absent from default dataclass serialization."""
        value: object = getattr(self, "_max_output_tokens", None)
        return value if isinstance(value, int) else None


@dataclass(frozen=True)
class LlmResponse:
    text: str
    #: The provider's own reason, passed through: ``stop``, ``tool_calls``, ...
    finish_reason: str
    tool_calls: list[LlmToolCall] = field(default_factory=list)
    #: None when the provider does not report one. NOT zero -- see
    #: :meth:`RunLedger.record_cost`.
    cost_usd: float | None = None
    #: What the provider needs sent back with this turn on the next request,
    #: such as Anthropic's ``thinking`` and ``thinking_signature``. Recorded with
    #: the assistant turn as ``additional_content``, the key prism's
    #: AssistantMessage uses, so a client built on prism-py can pass
    #: ``response.additional_content`` straight through.
    additional_content: dict[str, Any] = field(default_factory=dict)
    #: The document a structured turn parsed out of ``text``.
    #:
    #: None when the text held none -- an apology in prose, a truncated answer,
    #: a fence that never closed. The harness tells that case apart from a
    #: document with the wrong shape, because the caller's next move differs.
    structured: Any = None
    #: The rate-limit windows the provider reported with this answer
    #: (G-391.6), as :class:`~prism_harness.fallback.RateLimit` values or maps
    #: with ``name``, ``limit``, ``remaining`` and ``resets_at`` (unix
    #: seconds). Read only by a run with a fallback chain.
    rate_limits: list[Any] = field(default_factory=list)


LlmClient = Callable[[LlmRequest], LlmResponse]


@dataclass(frozen=True)
class PendingApproval:
    #: The APPROVAL id: what :func:`record_approval` answers. Not the tool call id.
    id: str
    tool: str
    arguments: dict[str, Any]
    tool_call_id: str = ""


@dataclass(frozen=True)
class AgentResponse:
    run_id: str
    text: str
    steps: int
    #: NAMES only, in call order.
    tool_calls: list[str]
    finish_reason: str
    #: Set when the run stopped because a tool needs a human.
    pending_approvals: list[PendingApproval] = field(default_factory=list)
    #: Set when the tree ran out of budget, or was cancelled. For the host:
    #: a cancel carries the host's own reason here.
    stopped_because: str | None = None
    #: Why the run stopped, as a fixed code (``cancelled``, ``steps``,
    #: ``cost``, ``cost_unenforceable``, ``time``) when it ran out or was
    #: cancelled. What a model is told about a stop is chosen from this code,
    #: never from ``stopped_because`` (G-387).
    stopped_code: str | None = None
    #: Set when the run parked on tools that outlast its turn (G-391.6 A):
    #: ``tool_call_id``, ``tool_name``, ``deadline_at``, ``handle`` of each
    #: call it waits on. Never a capability or its hash.
    awaiting_tool: list[dict[str, Any]] = field(default_factory=list)
    #: True when the run is ``awaiting_approval`` with NO pending approval
    #: listed: its own step is still the paused one, and every approval it
    #: asked for was decided meanwhile (G-387 round 17 decision 8; round 18,
    #: A20; the reference's ``decidedAwaitingResume``). A send with an empty
    #: prompt acts on the decisions. A stream consumer must not wait for an
    #: approval to appear.
    decided_awaiting_resume: bool = False


@dataclass(frozen=True)
class StructuredAgentResponse(AgentResponse):
    """One structured run's result: the document, and the text it was read from.

    BOTH, not one. ``structured`` is what the caller asked for, and ``text`` is
    what the model actually sent -- which is also exactly what the thread stored,
    so a transcript and a parse can be compared rather than trusted.
    """

    #: Checked against the schema before it got here; a run that could not
    #: produce one raised.
    structured: Any = None


#: What a tool call the cancel check refused records as its result (G-285).
CANCEL_REFUSAL = "Not run: the run was cancelled."

#: How long resolving approvals may hold the session lock: long enough for a tool to run.
_RESOLUTION_LOCK_SECONDS = 300

#: The session key, run context and run id of the turn whose tools are running
#: in this context. A subagent child started by one of those tools spends from
#: it, and joins the run tree that run is recorded in (G-381).
_TURN_RUN: ContextVar[tuple[str, RunContext, str] | None] = ContextVar(
    "prism_harness_turn_run", default=None
)


def current_turn_run_id(session_key: str) -> str | None:
    """The run id of the turn on that session whose tools are running now, or
    None outside one. Internal: the subagent runner marks the context it starts
    a child under with it, so the child joins that run's tree and no other."""
    turn = _TURN_RUN.get()
    if turn is None or turn[0] != session_key:
        return None
    return turn[2]


def current_turn_run(session_key: str | None = None) -> RunContext | None:
    """The run context of the turn whose tools are running now, or None
    outside a turn. Its budget is the turn's own, already narrowed by every
    limit that applies to it, a shared plan budget included.

    With ``session_key``, only a turn on that session: a tool built for one
    session that runs inside another session's turn does not borrow it."""
    turn = _TURN_RUN.get()
    if turn is None or (session_key is not None and turn[0] != session_key):
        return None
    return turn[1]


#: How long a second worker waits for that lock before giving up without running anything.
_RESOLUTION_WAIT_SECONDS = 30

#: The sessions whose approvals are being resolved in this context, each
#: with the session lock's CONFIGURED ttl and wait (G-387 round 16): a
#: decision a tool records on its own session while the resolver holds that
#: lock waits only as long as the agent is configured to, never a fixed 30 s.
_RESOLVING: ContextVar[dict[str, tuple[float, float]] | None] = ContextVar(
    "prism_harness_resolving", default=None
)

#: What a decision recorded from inside a running approved call on its own
#: session is refused with: a fixed text, so no session key, thread key,
#: participant or session name reaches the model through the tool's result.
_OWN_SESSION_LOCKED = (
    "A decision cannot be recorded on this session while one of its approved calls is "
    "running; it was not recorded. Record it after the turn."
)


class RuntimeConfig(TypedDict, total=False):
    provider: str | None
    model: str | None
    max_steps_ceiling: int | None
    max_output_tokens_per_call: int | None
    lock_ttl: int
    lock_wait: int
    #: Positive finite USD this NAMED agent may spend per root run tree, against
    #: the tree's own ledger. Read only from ``agents=``; no per-day window.
    spend_ceiling: float | None
    #: One cap per model step for its retries and fallbacks together
    #: (G-391.6, shared with G-391.5): at most ``1 + step_retries`` calls.
    step_retries: int
    #: Waited between two attempts of one step, through the injected timer.
    fallback_backoff_ms: int
    #: Trusted per-provider/model prices, the reference's shape
    #: (``{provider: {model: {inputPerMTok, outputPerMTok, ...}}}``). A run
    #: with a fallback chain refuses to start (``budget_unpriced``) unless
    #: every binding it may be answered by, the primary included, is priced.
    pricing: dict[str, Any]
    #: The base URL the host's client uses for each provider
    #: (``{provider: url}``). Limit windows are kept per account, provider AND
    #: base URL (G-391.6 F10), so two endpoints under one provider name never
    #: share a window. Unlisted: the empty URL.
    provider_urls: dict[str, str]


class AgentRuntime:
    """Three properties matter more than the mechanics.

    **Every step is checked against the budget BEFORE it is taken**, not after.
    Checking afterwards means the step that broke the limit has already been
    paid for, which makes a budget a report rather than a control.

    **An approval stops the run and is written to the THREAD**, not held in
    memory. That is what makes it survive: the approval a person grants this
    morning is a durable row, so the worker that resumes tonight -- a different
    process, possibly after a deploy -- reads the same answer.

    **A tool that needs approval and has none DOES NOT RUN.** Failing closed is
    the only safe direction: an unanswered approval that executed anyway is
    exactly the outcome the whole mechanism exists to prevent.
    """

    def __init__(
        self,
        client: LlmClient,
        modes: ModeRegistry,
        tools: ToolRegistry,
        authorizer: ToolAuthorizer | None = None,
        events: HarnessEvents | None = None,
        config: RuntimeConfig | None = None,
        agents: dict[str, RuntimeConfig] | None = None,
        narrow_requested_tools: bool | None = None,
        allow_legacy_tool_list_widening: bool = False,
        tool_policy: ToolPolicy | None = None,
        plans: Plans | Mapping[str, Any] | None = None,
        limit_windows: LimitWindows | None = None,
        fallback_timer: FallbackTimer | None = None,
        pending_clock: Callable[[], int] | None = None,
    ) -> None:
        if narrow_requested_tools is not None and not isinstance(narrow_requested_tools, bool):
            raise TypeError("narrow_requested_tools must be a boolean")
        if not isinstance(allow_legacy_tool_list_widening, bool):
            raise TypeError("allow_legacy_tool_list_widening must be a boolean")
        if narrow_requested_tools is False:
            raise ValueError(
                "narrow_requested_tools=False is no longer supported. Remove it; use "
                "allow_legacy_tool_list_widening=True only to explicitly permit legacy tool-list widening."
            )
        if narrow_requested_tools is True and allow_legacy_tool_list_widening:
            raise ValueError(
                "narrow_requested_tools=True conflicts with allow_legacy_tool_list_widening=True."
            )
        self._narrow_requested_tools = not allow_legacy_tool_list_widening
        self._client = client
        self._modes = modes
        self._tools = tools
        self._authorizer = authorizer
        self._events = events
        self._config = config.copy() if config is not None else RuntimeConfig()
        self._agents = {agent: options.copy() for agent, options in (agents or {}).items()}
        _validate_runtime_config(self._config)
        for agent, options in self._agents.items():
            validate_agent(agent)
            _validate_runtime_config(options)
        self._tool_policy = self._admit_policy(tool_policy or ToolPolicy.none())
        # Agent plans (G-360): off unless the host turns them on here AND the
        # session's mode sets ``plans``.
        self._plans = plans if isinstance(plans, Plans) else Plans(plans)
        self._plans._attach(modes, events)
        # The durable half of run tree budgets, for children resumed outside
        # the runner.
        self._trees = RunTrees()
        # Sequential provider fallback (G-391.6): what this process has read
        # of each (account, provider)'s limit windows, and the timer every
        # wait between attempts goes through. Both injectable.
        self._windows = limit_windows if limit_windows is not None else LimitWindows()
        self._timer = fallback_timer if fallback_timer is not None else default_timer()
        # The clock pending tool deadlines are read from (G-391.6 A), unix
        # seconds. Injectable so a test moves it deterministically.
        self._pending_clock = pending_clock

    @property
    def limit_windows(self) -> LimitWindows:
        """The limit windows this runtime's fallback reads (G-391.6)."""
        return self._windows

    def step_retries(self, session: Session) -> int:
        """The retries and fallbacks one model step may take (G-391.6)."""
        value = self._settings(session).get("step_retries", 2)
        return value if isinstance(value, int) and not isinstance(value, bool) else 2

    def fallback_backoff_ms(self, session: Session) -> int:
        """Milliseconds waited between two attempts of one step (G-391.6)."""
        value = self._settings(session).get("fallback_backoff_ms", 0)
        wait = value if isinstance(value, int) and not isinstance(value, bool) else 0
        return min(MAX_BACKOFF_MS, max(0, wait))

    @property
    def plans(self) -> Plans:
        """The agent plan settings and store (G-360)."""
        return self._plans

    def plan(self, session: Session) -> PlanHandle:
        """This session's agent plan (G-360).

        Off unless the host turned plans on (``plans={"enabled": True}``) AND
        the session's mode sets ``plans``; otherwise raises
        :class:`~prism_harness.plans.PlansDisabled`.
        """
        return self._plans.handle(session, self)

    def decide(
        self, session: Session, approval_id: str, approved: bool, reason: str | None = None
    ) -> None:
        """Record a person's decision, as :func:`record_approval` does, and let a
        plan held on it read the decision before the run resumes (G-360).

        Nothing runs until the next resume (``send(session, "")``). Who may decide is the
        application's decision: authorize before calling.
        """
        if type(approved) is not bool:
            raise TypeError("approved must be a bool")
        if reason is not None and not isinstance(reason, str):
            raise TypeError("reason must be a string or None")
        options = self._settings(session)
        _record_decision(
            session,
            exact_text(approval_id, DECISION),
            approved,
            None if reason is None else checked_form(reason, DECISION),
            options.get("lock_ttl", _RESOLUTION_LOCK_SECONDS),
            options.get("lock_wait", _RESOLUTION_WAIT_SECONDS),
            self._pending_now(),
        )
        self._plans.decided(session)

    def cancel(self, session: Session, run_id: str) -> CancelOutcome:
        """Ask a run of this session to stop (G-285), from any process, with
        ``run.cancel_requested`` (and, for a run parked on a person,
        ``run.cancelled``) emitted on this runtime's events. See
        :meth:`Session.cancel` for the contract.

        Who may cancel is the application's decision: authorize before calling.
        """
        return session.cancel(run_id, self._events, self)

    def lock_ttl(self, session: Session) -> int:
        """How long a held session lock lasts for this session's agent."""
        ttl = self._settings(session).get("lock_ttl", _RESOLUTION_LOCK_SECONDS)
        return (
            ttl if isinstance(ttl, int) and not isinstance(ttl, bool) else _RESOLUTION_LOCK_SECONDS
        )

    @property
    def tool_policy(self) -> ToolPolicy:
        """The host tool policy in force (G-326)."""
        return self._tool_policy

    def set_tool_policy(self, policy: ToolPolicy) -> None:
        """Replace the host tool policy (G-326).

        Applies from the next tool call. A call already waiting on a person
        keeps waiting: a policy that would now allow it does not run it. A call
        the old policy allowed that has not started yet is refused, not run,
        when the new policy no longer allows it, so a revoke takes effect at
        once. Validated against the registered tools' declarations: a policy
        naming a tool that declares ``destructive`` raises ``HarnessError``
        (``tool_policy_refused``) and the old policy stays.
        """
        self._tool_policy = self._admit_policy(policy)

    def _admit_policy(self, policy: ToolPolicy) -> ToolPolicy:
        if not isinstance(policy, ToolPolicy):
            raise TypeError("tool_policy must be a ToolPolicy")
        return ToolPolicy.from_json(policy.to_json(), self._tools.declarations())

    def _tool_decision(
        self,
        kind: type[
            ToolAutoAllowed | ToolApprovalAsked | ToolApproved | ToolDenied | ToolApprovalExpired
        ],
        session: Session,
        run_id: str,
        call: ToolCallInput,
        tool: HarnessTool | None,
        decided_by: str,
    ) -> None:
        if self._events is None:
            return
        self._events.emit(
            kind(
                run_id=run_id,
                session_key=session.key(),
                policy_revision=self._tool_policy.revision,
                server=tool_declaration(tool).server if tool is not None else None,
                tool=call.name,
                args_digest=args_digest(dict(call.arguments)),
                decided_by=decided_by,
                harness_agent=session.agent,
            )
        )

    def _settings(self, session: Session) -> RuntimeConfig:
        return {
            **self._config,
            **(self._agents.get(session.agent, {}) if session.agent is not None else {}),
        }

    def _starting_child(
        self,
        context: RunContext,
        parent_run_id: str | None = None,
        parent_session_key: str | None = None,
        start: Mapping[str, Any] | None = None,
    ) -> RunContext:
        """Internal: the subagent runner marks the context it starts a child
        under as its own, so only that context saves the child's binding, with
        the run and session of the ACTIVE turn starting it (None outside one):
        the child joins that run's tree once the run is verified live.
        ``start`` is what the start is for (``task``, ``mode``, ``hosts``),
        read by the start gate (G-387)."""
        return self._trees.starting_child(context, parent_run_id, parent_session_key, start)

    def mode_for(self, session: Session) -> AgentMode:
        """The mode a session's next run resolves, refusing a malformed one."""
        return self._modes.for_agent(session.agent).resolve(session.mode())

    def _bounded_run(self, session: Session, run: RunContext) -> RunContext:
        """The run under this agent's label and output ceiling. Its STEPS are
        not touched here: ``max_steps_ceiling`` is one input of the run's
        allowance (G-387), absolute on the run's whole count."""
        run = self._labelled(session, run)
        options, budget = self._settings(session), run.budget
        output = options.get("max_output_tokens_per_call")
        if output is None:
            return run
        return RunContext(
            run.ledger,
            RunBudget(
                budget.max_steps,
                budget.max_cost_usd,
                budget.max_seconds,
                budget.max_output_tokens_per_call
                if output is None
                else min(budget.max_output_tokens_per_call or output, output),
            ),
            run.parent_run_id,
            run.depth,
            run.agent,
            run.spend_ceiling,
            run.binding,
            run.fallback,
        )

    def _labelled(self, session: Session, run: RunContext) -> RunContext:
        """The context spending as this session's agent, under that agent's ceiling.

        Same ledger, always: a label is not a second account.
        """
        ceiling = (
            self._agents.get(session.agent, {}).get("spend_ceiling")
            if session.agent is not None
            else None
        )
        return RunContext(
            run.ledger,
            run.budget,
            run.parent_run_id,
            run.depth,
            session.agent,
            ceiling,
            run.binding,
            run.fallback,
        )

    def _binding(self, session: Session, mode: AgentMode, run: RunContext) -> tuple[str, str]:
        """Provider and model, each resolved on its own (G-321).

        Root: session override > mode > agent default > global. A subagent
        child: the parent's session override only when the subagent asked,
        then the declaration, its own mode, the parent's mode within the same
        agent, then the agent and global defaults. See :class:`ChildBinding`.
        """
        options = self._settings(session)
        child = run.binding
        if child is None:
            providers = [session.provider(), mode.provider]
            models = [session.model(), mode.model]
        else:
            providers = [
                child.session_provider,
                child.declared_provider,
                mode.provider,
                child.parent_mode_provider,
            ]
            models = [
                child.session_model,
                child.declared_model,
                mode.model,
                child.parent_mode_model,
            ]
        return (
            _first([*providers, options.get("provider")]),
            _first([*models, options.get("model")]),
        )

    def effective_tools(
        self, session: Session, mode_name: str | None = None
    ) -> list[dict[str, str]]:
        mode = self._modes.for_agent(session.agent).resolve(
            mode_name if mode_name is not None else session.mode()
        )
        return self._offer(session, mode)[1]

    def _offer(
        self, session: Session, mode: AgentMode, requested: Sequence[str] | None = None
    ) -> tuple[list[HarnessTool], list[dict[str, str]]]:
        def resolve(view: Session) -> tuple[list[HarnessTool], list[dict[str, str]]]:
            names = (
                _narrowed_tools(mode.tools, requested)
                if session.agent is not None or self._narrow_requested_tools
                else (requested or mode.tools)
            )
            detailed = self._tools.resolve_detailed(names, view)
            tools = {name: entry.tool for name, entry in detailed.items()}
            if view.agent is not None and "complete_task" in tools:
                authorizer = (
                    self._authorizer.for_agent(view.agent) if self._authorizer is not None else None
                )
                if authorizer is None or not authorizer.enabled or not authorizer.has_call_policy():
                    raise HarnessError(
                        "unsafe_authorization_configuration",
                        "Named task completion requires enabled authorization and an explicit call policy.",
                    )
            offered = (
                self._authorizer.allowed(view, tools)
                if self._authorizer is not None
                else list(tools.values())
            )
            ownership = {entry.tool.name: entry for entry in detailed.values()}
            return offered, [
                {
                    "name": tool.name,
                    "owner": ownership[tool.name].owner,
                    "source": ownership[tool.name].source,
                }
                for tool in offered
            ]

        return session.resolve_read_only(mode.name, resolve)

    def send(
        self,
        session: Session,
        prompt: str,
        tool_names: Sequence[str] | None = None,
        context: RunContext | None = None,
        additional_content: Sequence[object] = (),
        *,
        actor: str | None = None,
    ) -> AgentResponse:
        """Run a turn.

        An EMPTY prompt is meaningful and not an error: it is how a run resumes
        after an approval, because the conversation already contains the
        request, the decision, and everything before them. A new prompt there
        would be a second instruction competing with the one the tool call came
        from.

        ``additional_content`` is media sent with the prompt. See
        :func:`prism_harness.attachments.admit_attachments` for what is refused.

        ``actor`` is WHO THE TURN RUNS AS, as the host authenticated it (None:
        nobody). A turn that goes pending on a tool that outlasts it keeps it
        in its resume record (``actor``; the agent it spends as is
        ``agent``), never read back: the turn resumed once its tools settle
        runs as whoever settled the last call. An actor that is not a
        non-empty plain ``str`` is refused before anything is written.
        """
        run_actor = None if actor is None else _plain_actor(actor, "run actor")
        return self._turn(
            session, prompt, tool_names, context, additional_content, run_actor=run_actor
        )

    def send_structured(
        self,
        session: Session,
        prompt: str,
        schema: dict[str, Any],
        tool_names: Sequence[str] | None = None,
        context: RunContext | None = None,
        additional_content: Sequence[object] = (),
    ) -> StructuredAgentResponse:
        """A turn whose answer is a document.

        The same run as :meth:`send` -- same mode, tools, budget, events,
        approvals -- with a schema the answer has to satisfy. The schema travels
        on the request for the client to hand its provider, and what comes back
        is checked against it here before the caller sees it.

        WHAT THE THREAD KEEPS IS THE TEXT, with the parsed document beside it as
        ``structured`` in the assistant row's ``additional_content``. Never
        instead of it: a later turn replays this conversation as messages, and a
        transcript that reads differently because of the SHAPE of the request
        that produced it is a difference nothing reports.

        A FAILED DOCUMENT IS STILL RECORDED, and then raised. The exchange
        happened, and a thread that omits the answer it did not like cannot
        explain the retry sitting next to it. The run is marked failed and
        ``RunFailed`` is emitted, as for any other failure.

        :raises HarnessError: ``structured_unreadable`` or
            ``structured_schema_violation``.
        """
        response = self._turn(session, prompt, tool_names, context, additional_content, schema)

        # Narrowed by _turn: with a schema it always returns the structured shape.
        assert isinstance(response, StructuredAgentResponse)

        return response

    def _turn(
        self,
        session: Session,
        prompt: str,
        tool_names: Sequence[str] | None = None,
        context: RunContext | None = None,
        additional_content: Sequence[object] = (),
        schema: dict[str, Any] | None = None,
        resume: Mapping[str, Any] | None = None,
        run_actor: str | None = None,
        resumes: str | None = None,
    ) -> AgentResponse:
        """A turn, run as ``run_actor`` (None: nobody). Every turn sets its
        own: a send made from inside another turn never runs as that turn's
        actor."""
        token = _RUN_ACTOR.set(run_actor)
        try:
            return self._turn_as_actor(
                session,
                prompt,
                tool_names,
                context,
                additional_content,
                schema,
                resume,
                resumes,
            )
        finally:
            _RUN_ACTOR.reset(token)

    def _turn_as_actor(
        self,
        session: Session,
        prompt: str,
        tool_names: Sequence[str] | None = None,
        context: RunContext | None = None,
        additional_content: Sequence[object] = (),
        schema: dict[str, Any] | None = None,
        resume: Mapping[str, Any] | None = None,
        resumes: str | None = None,
    ) -> AgentResponse:
        # A turn is never a runner start's OWN run, even one entered from
        # inside one (a hook or a host callback sending on a session): every
        # reader in it keeps the provisional rule until its own start, if it
        # is one, commits (G-387 round 11).
        # The turn's RUN LEASE (G-387 round 18, A10), taken before anything
        # is written: another run on the session still live refuses it
        # ``run_live``, and every row this turn writes as its own is fenced by
        # it (G-414).
        # The session this runtime serves asks it which tools a step it parks
        # is supplied (G-387 round 18, G-493), unless the harness registered
        # a runtime for it: that one stays (Session._served_by).
        session._served_by(self)
        # The caller's tool names, copied once to plain data: every check
        # uses only the copy (round 18).
        if tool_names is not None:
            tool_names = stored_form(list(tool_names))
        if isinstance(prompt, str):
            prompt = stored_form(prompt)
        with (
            outside_any_start(),
            session.run_lease(self.lock_ttl(session), prompt != "", exclusive=resumes is not None),
        ):
            # The resume of a settled step (``resumes``, the run that went
            # pending) reads the run again under the session lock, now that
            # its lease is held: another turn may have run since the settle
            # released the lock. Unless the session's run is still that run,
            # still waiting on its tools, with no cancel and no held step
            # recorded since, it does nothing and writes nothing.
            if resumes is not None and not session.lock(
                lambda live: self._resumable(live, resumes),
                *self._locks(session, self._completion_wait(session)),
            ):
                raise _ResumeMovedOn
            return self._run_turn(
                session, prompt, tool_names, context, additional_content, schema, resume, resumes
            )

    def _resumable(self, live: Session, run_id: str) -> bool:
        """Under the session lock, before a settled step's resume begins its
        run: the run is still waiting on its tools (:func:`_still_waiting`),
        and the thread still the one it settled: no gated call left without
        an outcome and no earlier step left unanswered."""
        if not _still_waiting(live, run_id):
            return False
        stored = live.thread().rows()
        mode = self._modes.for_agent(live.agent).resolve(live.mode())
        return self._unresolved(live, mode, stored) is None and not replaced_earlier_steps(stored)

    def offers_now(self, session: Session) -> frozenset[str]:
        """The names of the tools ``session``'s offer holds now, as a turn
        would offer them (the mode's list as sources supply it and the
        authorizer allows it, and the harness's own plan tools): what a write
        that parks a step records against (G-387 round 18, G-493). An offer
        that cannot be resolved holds nothing (fail closed).

        Internal: asked by the thread the session hands out."""
        try:
            mode = self._modes.for_agent(session.agent).resolve(session.mode())
            offered = self._offer(session, mode)[0]
            offered, _ = self._with_plan_tools(session, mode, offered, None)
        except HarnessError:
            return frozenset()
        return frozenset(tool.name for tool in offered)

    def _run_turn(
        self,
        session: Session,
        prompt: str,
        tool_names: Sequence[str] | None,
        context: RunContext | None,
        additional_content: Sequence[object],
        schema: dict[str, Any] | None,
        resume: Mapping[str, Any] | None = None,
        resumes: str | None = None,
    ) -> AgentResponse:
        # Refused before a run exists: a bad attachment is a mistake in the call,
        # and it should not cost a run, events or budget.
        attachments = admit_attachments(prompt, additional_content)
        # A turn waiting on a tool that outlasts it takes no new message, no
        # resume and no runner start (G-391.6 A): refused before any run row.
        # Calls past their deadline settle as expired first; once none is
        # pending the held step is recorded and this turn proceeds.
        entry = self._settings(session)
        _settle_at_entry(
            session,
            self._pending_now(),
            entry.get("lock_ttl", _RESOLUTION_LOCK_SECONDS),
            entry.get("lock_wait", _RESOLUTION_WAIT_SECONDS),
            self._announce_cancelled,
            self._emit,
        )
        # A cancelled run never resumes (G-285): refused before it begins,
        # with no run, no event and no provider call.
        if session.resumes_cancelled_run(prompt):
            raise HarnessError.run_cancelled()
        # The parked run an empty-prompt turn continues, read before this run
        # begins: a cancel written for it while this turn starts stops this
        # turn too (G-285).
        resumed = session.run() if prompt == "" else None
        resumed_from = resumed.get("id") if isinstance(resumed, dict) else None
        kind = self._trees.context_kind(context)
        # A runner start names the child's mode on its context: the session's
        # mode is written only once the start is committed (G-387 start gate).
        start = self._trees.start_of(context) if kind == "runner" else None
        start_mode = start.get("mode") if start is not None else None
        mode = self._modes.for_agent(session.agent).resolve(
            start_mode if isinstance(start_mode, str) else session.mode()
        )
        run_id = str(uuid.uuid4())
        base = context or RunContext.root(run_id, RunBudget(mode.max_steps))
        # A resume with no context continues the run that paused (G-321 E):
        # a subagent child keeps the provider and model binding the runner gave
        # it, and a named agent keeps what it had spent against its ceiling.
        # Both are read from the paused row, which the harness wrote.
        history = session.thread().rows()
        paused = paused_approval_row(history) if prompt == "" and context is None else None
        # The binding: from the runner's own context when the runner starts
        # the child, even under a run tree the host built
        # (RunTrees.binding_context_kind); otherwise the one SAVED with the
        # child session, which a context the host supplies never replaces. A
        # child paused before the binding was saved there carries it on its
        # paused row. A session the
        # runner started as a child (it has saved run tree references) with no
        # binding anywhere is refused rather than run on the root rules, which
        # would send its conversation to a provider nobody chose for it.
        # A host context on a session that was never a child keeps the
        # binding it states for that turn; it is never saved. The rule is
        # binding_route(), the one the harness-plans corpus pins.
        saved_binding = ChildBinding.from_row(session.child_binding())
        if saved_binding is None and not session.child_provisional():
            # A runner start's records are absent until its task row (G-387
            # round 9), and so is anything older they replaced: never read
            # back from a paused row instead.
            tail = paused_approval_row(history)
            saved_binding = ChildBinding.from_row(tail.get("harness_binding")) if tail else None
        route = binding_route(
            self._trees.binding_context_kind(context),
            context is not None and context.binding is not None,
            saved_binding is not None,
            session.child_refs() is not None,
        )
        if route["binding"] == "refused":
            raise HarnessError.child_binding_missing()
        runner_binding = (
            context.binding if context is not None and route["binding"] == "runner" else None
        )
        if route["binding"] == "saved" and saved_binding is not None:
            base = base.with_binding(saved_binding)
        run = self._bounded_run(session, base)
        # Which run tree this run belongs to, and how deep it is, decided ONCE
        # (G-381): every consumer below reads this record and nothing else.
        member = self._trees.membership_of(session, run_id, context, prompt)
        run = replace(run, depth=member["depth"])
        if paused is not None and run.agent is not None and "harness_agent_spend" in paused:
            run.ledger.carry_agent_spend(
                run.agent, *carried_agent_spend(paused["harness_agent_spend"])
            )
        provider, model = self._binding(session, mode, run)
        thread = session.thread()

        if kind != "runner" and run.too_deep():
            raise HarnessError.run_not_permitted(
                f"This run is nested {run.depth} deep, at or past the ceiling. Nobody debugs a "
                "tree that deep, and a configuration that produced one is a mistake worth "
                "reporting rather than executing."
            )

        # A runner start READS every fact first, asks the start gate ONCE, and
        # commits only what the gate lets through: the tree hold, then the
        # child's records in one locked write. A refusal writes nothing.
        started = (
            self._start_child(
                session, mode, run, run_id, member, context, prompt, start or {}, runner_binding
            )
            if kind == "runner"
            else None
        )
        # Committed: from here to the end of its run, the start's own run
        # reads what it committed on its own Session (G-387 round 11): its
        # mode, binding, refs, depth, ceiling and run. Every other reader
        # keeps the provisional rule until the task row. Left before any
        # failure is cleaned up, so the cleanup reads as any outside reader.
        leave_own = session.enter_own_start(run_id) if started is not None else _nothing
        try:
            # The run itself: for a runner start, only now that it is committed
            # (its mode was written with the child's records, in (b)).
            # A runner start's run is absent from the run state and the run
            # history until its task row is recorded (G-387 round 9).
            session.begin_run(
                run_id,
                mode.name,
                provider,
                model,
                tree=member["tree"],
                depth=member["depth"],
                provisional=started is not None,
                parent_run_id=run.parent_run_id,
                root_run_id=run.root_run_id,
                resumes=resumes,
            )
        except BaseException:
            # Every exception, a BaseException included (G-387 round 10):
            # releasing the start's holds does not depend on what was raised,
            # and the exception still propagates. No run began, so there is
            # no run to fail and no event to end.
            leave_own()
            if started is not None:
                # The run could not begin: the child is put back as it was,
                # and the start's tree hold released. Housekeeping: the
                # start's writes are provisional, absent until a task row.
                self._undo_start(session, member, run_id, started)
                _quietly(lambda: self._trees.finished(session, run_id))
            raise

        turn_token = None
        # Every check this run's tree makes reads this run's durable cancel
        # flag (and the parked run it resumes), for as long as the run
        # executes here (G-285).
        unwatch = run.ledger.watch_cancel(
            lambda: (
                session.cancel_requested_for(run_id)
                or (
                    isinstance(resumed_from, str)
                    and resumed_from != run_id
                    and session.cancel_requested_for(resumed_from)
                )
            )
        )
        # Set at the task-row write itself: the in-memory fact that the
        # start's task row is in the thread (G-387 round 13). Read before any
        # undo, never a store read.
        task_recorded = [False]
        # From here the run has begun: everything it does, its RunStarted
        # included, is inside this try (G-387 round 12), so whatever raises
        # (a store write, a listener's BaseException, an emit that throws)
        # fails THIS run by class name, releases its holds and ends it with
        # RunFailed, a root run as much as a runner start.
        try:
            # Recorded before any tool can run, so a child started from this
            # turn finds it; dropped when the run finishes.
            self._trees.record(session, run_id, member, run)
            # A turn continuing a run tree a person cancelled began (it is in
            # the record), but never starts: it is closed cancelled with its
            # own run.cancelled and no run.started (G-285 R2, hrc-0014).
            if self._trees.continues_cancelled(session, run_id, member):
                raise HarnessError.run_cancelled()
            self._emit(
                RunStarted(
                    run_id=run_id,
                    session_key=session.key(),
                    mode=mode.name,
                    provider=provider,
                    model=model,
                    root_run_id=run.root_run_id,
                    depth=run.depth,
                    at=_now(),
                    harness_agent=session.agent,
                )
            )
            # Its sequential fallback, every binding priced before the first
            # call or any decision is acted on (G-391.6).
            fallback = self._fallback_plan(session, mode, provider, model, run, run_id)
            # The plan context (G-360), computed once per run and never stored:
            # a system prompt contribution, not a message. A turn with a new
            # user message reads the plan as if nothing were pending.
            plan_context = self._plans.context(session, prompt, mode.name)
            system_prompt = (
                mode.system_prompt
                if plan_context == ""
                else "\n\n".join(part for part in (mode.system_prompt, plan_context) if part)
            )
            if session.agent is None and not self._narrow_requested_tools:
                resolved = self._tools.resolve(
                    list(tool_names) if tool_names else mode.tools, session
                )
                offered = (
                    self._authorizer.allowed(session, resolved)
                    if self._authorizer is not None
                    else list(resolved.values())
                )
            else:
                offered = self._offer(session, mode, tool_names)[0]
            stored = thread.rows()
            scope = approval_tool_scope(stored)
            if scope is None and resume is not None:
                # The turn a settled pending tool resumes offers no tool the
                # run that went pending was not offered (G-391.6 A, F1): its
                # stored offer, after narrowing and authorization, is
                # intersected with what this turn would offer.
                scope = ([str(name) for name in resume["offer"]], False)
            # A resume is judged ONLY by what its step recorded when it
            # parked (G-387 round 18, G-493): the record of the calls no
            # source supplied and, on the harness's own row, the tool
            # names it offered. The resuming runtime's offer only ever
            # narrows that. A step that cannot be judged so (no record on
            # a host row or a row with no recorded names, a record that
            # cannot be read, or one that contradicts the row's names) is
            # refused, with nothing written and nothing run; a new
            # message still supersedes it.
            # Such a step can only be DENIED (G-387 round 18): with at
            # least one of its open calls denied, the resolution closes
            # every open call with a not-run outcome in one fenced write
            # (an approved call included: its handler never runs) and
            # the run moves on. Approving it, or deciding nothing, is
            # refused as above.
            # This read holds no lock: the resolver judges the step
            # again from the rows it reads under the lock, and answers
            # only the step judged here (``judged``).
            if (
                prompt == ""
                and _only_deniable(stored)
                and not _denies(self._unresolved(session, mode, stored))
            ):
                raise HarnessError.offer_unverifiable()
            # The run's step allowance (G-387), from facts the harness wrote
            # itself: what the parked run this turn resumes had used (its own
            # row's count, children included), a child's saved ceiling, the
            # context and max_steps_ceiling. Worked out first without the
            # tree and plan grants, which it then asks for.
            if started is not None:
                facts, forged = dict(started["facts"]), False
            else:
                facts, forged = self._allowance_facts(
                    session, mode, kind, context, prompt, stored, saved_binding
                )
                if resume is not None:
                    # The run that went pending is the SAME run (F1): what it
                    # had used counts against the same cap, and what its
                    # agent had spent against the same ceiling.
                    facts["used"] = max(int(facts["used"]), int(resume["steps_used"]))
                    spend = resume.get("agent_spend")
                    if run.agent is not None and spend is not None:
                        run.ledger.carry_agent_spend(run.agent, *carried_agent_spend(spend))
            claimed = started is not None
            if kind != "runner" and facts["saved_ceiling"] is not None and not forged:
                # A child's saved ceiling is its DELEGATION's budget: the
                # steps it used since the runner last started it are counted
                # durably, live holds included, and this run claims what it
                # may take from them in the same locked write, so two turns on
                # the child at once, or many in a row, never total more.
                def decide(counted: int | None) -> int:
                    if counted is None:
                        return 0
                    facts["used"] = max(int(facts["used"]), counted)
                    return int(_allowance(facts, False)["own_left"])

                counted = session.claim_child_steps(
                    run_id, self._plans.now(), self.lock_ttl(session), False, decide
                )
                forged = counted is None
                claimed = True
            first = _allowance(facts, forged) if started is None else started["first"]
            if kind in ("none", "metadata"):
                # A resume is the SAME run: the fresh ledger continues its
                # count, so what the run reports includes the steps before the
                # pause. Never on a context's ledger, which is someone else's.
                run.ledger.record_steps(first["used"])
            # A runner start counts from the ledger as its gate READ it: steps
            # spent on the context since then count against the child.
            begin_steps = run.ledger.steps if started is None else int(started["base"])
            self._trees.members[run_id]["begin_steps"] = begin_steps
            self._trees.members[run_id]["context_kind"] = kind
            self._trees.members[run_id]["child_claim"] = claimed
            # A root run opens a tree; any turn on a child session the runner
            # did not start (an answer, a new message, or a host context)
            # continues the run tree it was saved with, holding what its own
            # allowance leaves, in one locked write. The runner's own context
            # is left alone. Then the plan's own turns hold from the plan's
            # shared budget what the run and its tree leave (G-366).
            run, tree_left = self._trees.root_run(
                session, run_id, run, member, self.lock_ttl(session), first["own_left"]
            )
            # A runner start spends from its parent's run, never from a plan
            # ledger of its own (its gate refused one); its tree grant is the
            # one its commit held.
            if started is None:
                run, plan_left = self._plans.plan_turn(
                    session,
                    run_id,
                    run,
                    context,
                    self.lock_ttl(session),
                    prompt,
                    kind,
                    first["own_left"] if tree_left is None else min(first["own_left"], tree_left),
                )
            else:
                tree_left, plan_left = started["tree_left"], None
            facts = {**facts, "tree_left": tree_left, "plan_left": plan_left}
            allowed = _allowance(facts, forged)
            if started is None and prompt != "" and allowed["allowance"] == 0:
                # A NEW prompt resumes no recorded decision, so with nothing
                # left it is refused before anything is recorded. Only a resume
                # acts on its decisions with no model step (G-387).
                asked = (
                    first["own_left"] if tree_left is None else min(first["own_left"], tree_left)
                )
                if plan_left == 0 and asked > 0:
                    raise HarnessError(
                        plan_budget.EXHAUSTED,
                        "This plan step may not proceed (plan_budget_exhausted): the plan's "
                        "shared budget has nothing left.",
                    )
                raise HarnessError.run_not_permitted(
                    "This run may not proceed: its step allowance is spent."
                )
            # Narrowed ONCE, and recorded beside the membership: the loop's
            # step gate, the paused row, a runner start's gate and a child's
            # tree hold all read this and nothing else.
            if resume is not None:
                # Never more than the run that went pending had left (R1).
                allowed = {
                    **allowed,
                    "allowance": min(int(allowed["allowance"]), int(resume["steps_left"])),
                }
                if resume["cost_left"] is not None:
                    # Only ever narrows the configured cap (the min of both).
                    configured = run.budget.max_cost_usd
                    capped = float(resume["cost_left"])
                    run = replace(
                        run,
                        budget=replace(
                            run.budget,
                            max_cost_usd=capped if configured is None else min(configured, capped),
                        ),
                    )
            run = replace(
                run, budget=replace(run.budget, max_steps=begin_steps + allowed["allowance"])
            )
            self._trees.allot(
                run_id, {**allowed, "facts": facts, "forged": forged}, begin_steps, run.budget
            )
            # From here every tool the turn runs, a subagent included, runs
            # under this run context (G-366).
            turn_token = _TURN_RUN.set((session.key(), run, run_id))
            # A step with NO trusted offer (a host's, an older worker's): every
            # tool its approval requests name is offered PERSON-GATED for the
            # whole resumed run, resolution and continuation alike (G-387
            # round 18, A2, the reference's rule): a call to one runs only on
            # a person's recorded approval of that exact call; neither the
            # mode's gate setting nor the host's tool policy (wildcard trust
            # included) waives it. A denied tool stays offered (the
            # resolution answers its request), and is never callable without
            # a new approval.
            # What a source supplies to this session for the mode's own list
            # (the authorizer's say included), before a resumed step's scope
            # narrows it (G-387 round 18, G-472 E2, the reference's rule): a
            # paused call to a tool the mode LISTS (by name or under "*") that
            # nothing supplies is NOT OFFERED. Unknown when this send names
            # its own tools: then no call is read so.
            supplied: set[str] | None = None if tool_names else {tool.name for tool in offered}
            person_gated: frozenset[str] = frozenset()
            if scope is not None:
                names, legacy = scope
                if legacy:
                    person_gated = frozenset(names)
                    logging.getLogger(__name__).warning(
                        "Pending approval has no valid stored tool scope; offering the requested tools only."
                    )
                offered = [
                    tool
                    for tool in offered
                    if tool.name in names and ("*" in mode.tools or tool.name in mode.tools)
                ]
            offered, plan_gates = self._with_plan_tools(session, mode, offered, scope)
            if supplied is not None:
                supplied |= {tool.name for tool in offered}
            listed = frozenset(mode.tools)
            frozen = None if supplied is None else frozenset(supplied)

            def unsupplied_in(rows: list[dict[str, Any]]) -> Unsupplied:
                """Which calls of the step in ``rows`` were unsupplied, read
                from ``rows``: the resolver calls it on the rows it reads
                under the lock, never on this unlocked read."""
                # What was supplied when the step PARKED (G-387 round 18,
                # G-493): the offer the runtime stored on its own step, in the
                # same leased write as the step, and read only on a step the
                # harness wrote. A call whose tool it did not hold never runs,
                # even once supplied. A step with no stored offer is judged by
                # what is supplied now.
                held = approval_tool_scope(rows)
                at_park = frozenset(held[0]) if held is not None and not held[1] else None
                # And whoever parked the step (a host too): the calls the park
                # write recorded unsupplied, by call id and approval id.
                parked = unsupplied_at_park(rows)

                def unsupplied(name: str, call_id: str | None, approval_id: str | None) -> bool:
                    if parked == EVERY_CALL_UNSUPPLIED:
                        return True
                    # Every call under a named id: a repeated id names them
                    # all (the entries were checked against the step as read).
                    if isinstance(parked, list) and any(
                        call_id == entry_call for entry_call, _ in parked
                    ):
                        return True
                    if at_park is not None and name not in at_park:
                        return True
                    return (
                        frozen is not None
                        and ("*" in listed or name in listed)
                        and name not in frozen
                    )

                return unsupplied

            called: list[str] = []

            if started is None and (
                run.ledger.cancel_requested() or run.ledger.cancelled or _time_spent(run)
            ):
                # A cancelled tree, or a context whose time is spent, acts on
                # no decision (an approval or a denial) and records no new
                # prompt: an approved call never runs after its tree was
                # cancelled or its time ran out. The decisions stay recorded
                # for a later resume that can act; the loop ends the run on the
                # cancellation or the time before any model step. A runner
                # start is committed once past its gate, so it records its task
                # as any runner start does, and the loop's gate stops it.
                return self._loop(
                    session,
                    mode,
                    run,
                    run_id,
                    provider,
                    model,
                    offered,
                    called,
                    schema,
                    system_prompt,
                    plan_gates,
                    fallback=fallback,
                    person_gated=person_gated,
                )

            # A resume (an empty prompt) acts on the decisions recorded since
            # the run stopped, FIRST, so the results land after the calls they
            # answer. A new prompt supersedes the step instead (DECISION B).
            # Never by a runner start (G-387 round 9): it acts on no recorded
            # decision, and its task row ends every call still pending on the
            # child, as not run.
            if started is None and prompt != "":
                # With attachments, the shape prism-ai-core's UserMessage.to_dict()
                # writes: the media parts, then the turn's own text as a trailing
                # text part, which from_dict() strips back off. Without them,
                # unchanged.
                turn: dict[str, Any] = (
                    {"type": "user", "content": prompt}
                    if not attachments
                    else {
                        "type": "user",
                        "content": prompt,
                        "additional_content": [*attachments, {"text": prompt}],
                        "additional_attributes": {},
                    }
                )
                # A NEW message supersedes the paused step (DECISION B, G-387
                # round 13): each of its calls with no result is denied,
                # whatever was decided on it, so nothing of it runs, and the
                # denials stand even if this turn then fails. ONE write, with
                # the user row (G-404), so no decision ever finds the step
                # replaced but still answerable. It never waits on a resume
                # (G-387 round 15): a call that resume is running has its
                # started row and is answered-in-progress, never denied.
                self._record_new_message(session, run_id, turn)
            if started is None:
                offered = self._resolve_approvals(
                    session,
                    mode,
                    offered,
                    run_id,
                    called,
                    scope is not None and scope[1],
                    stored if prompt == "" else None,
                    unsupplied_in,
                    _judged_step(stored) if prompt == "" else None,
                    run,
                    resumes,
                )

            ended: list[ToolCallInput] = []
            if prompt != "" and started is not None:
                ended = self._record_task(session, mode, run_id, prompt, attachments, task_recorded)
            if started is not None:
                # The task is recorded: the start is committed, and its tree
                # hold is the spending run's from now on. The task row is the
                # authority that confirms the start's provisional writes;
                # dropping the mark is housekeeping, and its failure changes
                # nothing.
                # Marked recorded FIRST, right after the write and before any
                # event (G-387 round 11): a listener that raises or re-enters
                # never makes a start whose task row exists be undone.
                started = None
                self._trees.committed(member, run_id)
                _quietly(lambda: session.confirm_child_start(run_id))
            # Only now, with the row that ended them durable and the start
            # marked recorded, the decision events for the calls it ended.
            for call in ended:
                try:
                    self._tool_decision(ToolDenied, session, run_id, call, None, "policy")
                except Exception as problem:  # noqa: BLE001 - the task row is recorded either way
                    logging.getLogger(__name__).warning(
                        "A tool decision event failed: %s.", class_label(problem)
                    )

            return self._loop(
                session,
                mode,
                run,
                run_id,
                provider,
                model,
                offered,
                called,
                schema,
                system_prompt,
                plan_gates,
                read_rows=len(stored),
                fallback=fallback,
                person_gated=person_gated,
            )
        except Exception as error:
            # THE MODEL'S OWN WORDS DO NOT BELONG IN A RUN ROW OR AN EVENT. A
            # schema violation names the values that missed, so its message
            # carries pieces of the document -- and an event carrying those would
            # put model output in every listener's telemetry, which is the same
            # reason tool arguments are names-only here. The document is already
            # in the thread, in full, where it is read deliberately rather than
            # shipped by default. An error that holds one records its CODE.
            # NOR DOES AN EXCEPTION'S MESSAGE (G-385): a provider, store, host
            # or tool wrote it, and it can carry anything. The harness has no
            # content capture of its own, so it records the class, the harness
            # code and a fixed description, never the message.
            # CLEANUP FIRST, and every step on its own: an exception whose
            # attributes cannot be read (a host subclass that never ran the
            # base constructor, a getter that raises) must not skip any of it.
            leave_own()
            if started is not None and task_recorded[0]:
                # Its task row is written: the start stands, whatever failed
                # after the write (G-387 round 13). Never undone.
                started = None
                _quietly(lambda: self._trees.committed(member, run_id))
                _quietly(lambda: session.confirm_child_start(run_id))
            if started is not None:
                # Failed before its task was recorded: the child is put back
                # as it was before the start, and the tree hold released.
                # Housekeeping: the start's writes are provisional.
                self._undo_start(session, member, run_id, started)
            failure = _failure(error)
            ending = _end_failed(session, run_id, run, error, failure)
            _quietly(lambda: self._plans.after_turn(session))
            # The holds released BEFORE RunFailed (G-387 round 12): a
            # listener never observes, or races, a hold about to go, and its
            # own BaseException cannot skip the release.
            _quietly(lambda: self._settle_child(session, run_id))
            _quietly(lambda: self._trees.finished(session, run_id))
            _quietly(lambda: self._announce_end(session, run_id, run, failure, ending))
            raise
        except BaseException as error:
            # Not an Exception (G-387 round 10): host code stopping the
            # process. What does not depend on the exception still runs (the
            # start's holds and the run's own holds released, the run marked
            # failed by class, and RunFailed emitted naming the class only, so
            # a listener never sees a run start with no end: round 11), and it
            # propagates unchanged.
            leave_own()
            if started is not None and task_recorded[0]:
                started = None
                _quietly(lambda: self._trees.committed(member, run_id))
                _quietly(lambda: session.confirm_child_start(run_id))
            if started is not None:
                self._undo_start(session, member, run_id, started)
            failure = _failure(error)
            ending = _end_failed(session, run_id, run, error, failure)
            # The plan reads the thread the run left, as on every other exit
            # (G-387 round 13).
            _quietly(lambda: self._plans.after_turn(session))
            _quietly(lambda: self._settle_child(session, run_id))
            _quietly(lambda: self._trees.finished(session, run_id))
            # Last: a listener's own BaseException cannot skip the holds.
            _quietly(lambda: self._announce_end(session, run_id, run, failure, ending))
            raise
        finally:
            unwatch()
            if turn_token is not None:
                _TURN_RUN.reset(turn_token)
            leave_own()

    def _announce_end(
        self,
        session: Session,
        run_id: str,
        run: RunContext,
        failure: str,
        ending: tuple[str, bool] | None,
    ) -> None:
        """The failed run's terminal event: ``run.cancelled`` INSTEAD of
        ``run.failed`` when it ended cancelled (G-285), and nothing when the
        cancel that settled it already announced its end."""
        if ending is not None and ending[0] == "cancelled":
            if ending[1]:
                self._emit(
                    RunCancelled(
                        run_id=run_id,
                        session_key=session.key(),
                        parent_run_id=run.parent_run_id,
                        root_run_id=run.root_run_id,
                        harness_agent=session.agent,
                        at=_now(),
                    )
                )
            return
        self._emit(
            RunFailed(
                run_id=run_id,
                session_key=session.key(),
                failure=failure,
                steps=run.ledger.steps,
                at=_now(),
                harness_agent=session.agent,
            )
        )

    def _start_child(
        self,
        session: Session,
        mode: AgentMode,
        run: RunContext,
        run_id: str,
        member: Mapping[str, Any],
        context: RunContext | None,
        prompt: str,
        start: Mapping[str, Any],
        binding: ChildBinding | None,
    ) -> dict[str, Any]:
        """A runner start (G-387 start gate): every fact it depends on READ
        first, :func:`~prism_harness.run_starts.gate` asked ONCE, then the
        commit, in order: (a) the tree hold, a conditional locked write;
        (b) the child's records (its count, binding, depth, ceiling and refs),
        one locked write that re-checks the child is not busy. A refusal at
        the gate or at either write raises
        :class:`~prism_harness.run_starts.StartRefused` having written nothing
        (a refused (b) releases (a)). A read that raises fails closed, before
        any write. The runtime then begins the run, (c)."""
        assert context is not None
        hosts = tuple(host for host in start.get("hosts", ()) if isinstance(host, RunContext))
        contexts = (run, *hosts)
        stored = session.thread().rows()
        # The ledger as the gate reads it: the run is narrowed from THIS, so a
        # step spent on the context after the read counts against the child.
        base = run.ledger.steps
        facts, _ = self._allowance_facts(session, mode, "runner", context, prompt, stored, None)
        # What the start's own allowance gives: the runner context's remainder
        # at that read, under every host context the start obeys, capped by
        # max_steps_ceiling.
        left = context.budget.max_steps - base
        for host in hosts:
            left = min(left, host.budget.max_steps - host.ledger.steps)
        facts["context_left"] = left
        first = _allowance(facts, False)
        now, ttl = self._plans.now(), self.lock_ttl(session)
        pending = "none"
        if _awaiting(stored):
            pending = "answerable" if _decidable(session, stored) else "unanswerable"
        if self._plans._ledger_for(session, prompt, context, "runner", mode.name) is not None:
            # Only the plan's own step run under a runner context routes to a
            # plan ledger, and that is refused (plan.budget_context).
            raise PlanRefused("plan.budget_context")
        tree_left = self._trees.start_grant(session, member, ttl)
        saved_tree, saved_plan_ledger = saved_refs(session)
        spends = member["spends"]
        refs = kept_refs(
            member,
            self._plans.ledger_of(spends) if isinstance(spends, str) else None,
            saved_tree,
            saved_plan_ledger,
            # A tree a person cancelled is not kept: starting the child again
            # is a new delegation, not a run of the cancelled tree (G-285).
            saved_tree is not None and tree_cancelled(session, saved_tree),
        )
        decided = gate(
            {
                "task": start.get("task", prompt),
                "too_deep": context.too_deep() or run.too_deep(),
                # A person's durable cancel of any run on these trees reads as
                # a cancel here too (G-285).
                "cancelled": any(
                    each.ledger.cancel_requested() or bool(each.ledger.cancelled)
                    for each in contexts
                ),
                "time_spent": any(_time_spent_closed(each) for each in contexts),
                "steps_left": first["own_left"],
                "cost": _cost_fact(contexts, run),
                "child_busy": session.child_live_hold(now, ttl),
                "child_pending": pending,
                "tree_left": tree_left,
                "plan_left": None,
            }
        )
        found = decided.get("gate")
        if not isinstance(found, dict):
            raise HarnessError.run_not_permitted("This runner start could not be decided.")
        if "refused" in found:
            raise StartRefused(str(found["refused"]), str(found["outcome"]))
        steps = int(found["start"]["steps"])

        def recheck() -> None:
            # Under (b)'s lock: the child's pending approvals re-read with the
            # gate's answerability rule, so an approval a person can answer,
            # parked since the gate read, refuses the start.
            rows = session.thread().rows()
            if _awaiting(rows) and _decidable(session, rows):
                raise StartRefused("child_waiting", "denied")

        # (a) the tree hold: refused (nothing stored) when a race since the
        # read shrank the grant.
        self._trees.child_started(session, member, ttl, tree_left, run_id)
        # (b) the child's records and its mode, in one locked write
        # re-checking busy and pending. What it replaced is kept, so a failure
        # before the task is recorded puts the child back (_undo_start).
        written: dict[str, Any] | None = None
        try:
            if binding is not None:
                written = session.start_child(
                    run_id,
                    now,
                    ttl,
                    steps,
                    binding.to_row(),
                    member["depth"],
                    first["ceiling"],
                    refs,
                    mode.name,
                    recheck,
                )
        except HarnessError as error:
            self._trees.release_start(session, member, run_id)
            if harness_code(error) == CHILD_TURN_LIVE:
                raise StartRefused("child_busy", "denied") from None
            raise
        except BaseException:
            self._trees.release_start(session, member, run_id)
            raise
        return {
            "facts": facts,
            "first": first,
            "steps": steps,
            "tree_left": tree_left,
            "base": base,
            "written": written,
        }

    def _undo_start(
        self,
        session: Session,
        member: Mapping[str, Any],
        run_id: str,
        started: Mapping[str, Any],
    ) -> None:
        """A committed runner start failed before its task was recorded: the
        child's records and mode go back to what they were before (b) (only
        where they are still what (b) wrote), its hold on the child's count
        goes with them, and the tree hold (a) is released. HOUSEKEEPING ONLY
        (G-387 round 9): what (b) wrote is provisional, absent to every reader
        until a task row confirms it, so a failed undo changes nothing a
        reader sees. Never raises: a failed write is reported by class, and a
        hold left behind is charged in full once it expires."""
        live = self._trees.members.get(run_id)
        if live is not None:
            live["child_claim"] = False
        written = started.get("written")
        if isinstance(written, dict):
            try:
                session.undo_child_start(run_id, written)
            except Exception as failure:  # noqa: BLE001 - charged in full once it expires
                logging.getLogger(__name__).warning(
                    "A child start could not be undone: %s.", class_label(failure)
                )
        _quietly(lambda: self._trees.release_start(session, member, run_id))

    def _record_task(
        self,
        session: Session,
        mode: AgentMode,
        run_id: str,
        prompt: str,
        attachments: Sequence[object],
        recorded: list[bool],
    ) -> list[ToolCallInput]:
        """A runner start's task row (G-387 round 9). It ENDS every call still
        pending on the child: each is recorded as not run, in the same write
        as the task, so no decision recorded on it (before the start, or by
        anyone while it ran) is ever acted on, by this start or any later
        turn. Under the session lock, reading the pending calls inside it.

        The row closing them carries :data:`ENDED_BY_START`,
        ``{approval_ids: [...]}``, the approvals it ended (rounds 11 and 12,
        the reference's shape): the only thing that marks them ended. Returns the
        calls it ended; their events are the caller's, once the start is
        marked recorded."""
        turn: dict[str, Any] = (
            {"type": "user", "content": prompt}
            if not attachments
            else {
                "type": "user",
                "content": prompt,
                "additional_content": [*attachments, {"text": prompt}],
                "additional_attributes": {},
            }
        )
        ended: list[ToolCallInput] = []

        def record(live: Session) -> None:
            rows: list[dict[str, Any]] = []
            thread = live.thread()
            stored = thread.rows()
            work = self._unresolved(live, mode, stored)
            if work is not None:
                calls, results, decisions, approval_ids, _, _, _, _ = work
                closing = [
                    ToolCallInput(
                        id=row["id"],
                        name=row["name"],
                        arguments=row["arguments"]
                        if isinstance(row.get("arguments"), dict)
                        else {},
                        result_id=row["result_id"],
                    )
                    for row in calls
                ]
                ended.extend(closing)
                # Each call ends with its OWN approval id (G-392), the ids in
                # the reference's mark (G-387 round 12).
                ended_row = ended_by_start_row(
                    closing,
                    approval_ids,
                    results,
                    list(decisions.values()),
                )
                # The step it ends, by position (G-387 round 15).
                rows.append(answering_step(ended_row, _step_position(thread, stored)))
            _record_in_run(thread, [*rows, turn], run_id)
            # Recorded as written AT the write (G-387 round 13): a failure
            # after it (the lock's release, an event, a read in cleanup) never
            # makes the start read as unrecorded, so it is never undone.
            recorded[0] = True

        options = self._settings(session)
        session.lock(
            record,
            options.get("lock_ttl", _RESOLUTION_LOCK_SECONDS),
            options.get("lock_wait", _RESOLUTION_WAIT_SECONDS),
        )
        return ended

    def _allowance_facts(
        self,
        session: Session,
        mode: AgentMode,
        kind: str,
        context: RunContext | None,
        prompt: str,
        stored: Sequence[Mapping[str, Any]],
        saved_binding: ChildBinding | None,
    ) -> tuple[dict[str, Any], bool]:
        """The facts a run's allowance is worked out from (G-387), and whether
        the parked row's steps-used count is not one the harness could have
        written (the run then fails closed: no model step).

        ``used`` is read for any turn that resumes a parked run (no new
        message, a row waiting on approvals) except a runner start, which is
        a new run: the larger of the row's ``harness_steps_used`` and the
        transcript's count of the run's own model steps. A row written before
        that field existed uses the transcript's count; a child with a saved
        ceiling, which always parks with its count, fails closed without one."""
        used = 0
        forged = False
        if kind != "runner":
            ceiling_state, _ = session.child_ceiling_state()
            tail = paused_approval_row(stored)
            # Linked: the runner saved something with the session, or its
            # parked row names the tree a child belongs to, or a binding on a
            # row written before rows carried their steps used (a legacy
            # child). A top-level session a host bound writes its binding on
            # its rows too, with its steps used, and is not a child.
            linked = (
                # A subagent child's address: whatever else was or was not
                # saved (a child parked by v0.5.3 saved nothing but its
                # thread), it is a child, and without a ceiling it fails closed.
                "::sub::" in session.scope
                or session.child_refs() is not None
                or session.child_binding() is not None
                or (tail is not None and "harness_tree" in tail)
                or (
                    tail is not None
                    and "harness_binding" in tail
                    and "harness_steps_used" not in tail
                )
            )
            if ceiling_state == "garbage" or (ceiling_state == "absent" and linked):
                # A linked child with no usable saved ceiling fails closed:
                # it acts on its decisions and takes no model step. Only a
                # session that was never a child runs on its mode.
                forged = True
            row = paused_approval_row(stored) if prompt == "" else None
            found = steps_used(row)
            if row is None:
                used = 0
            elif found == "forged":
                forged = True
            elif found == "absent" and session.child_ceiling() is not None:
                # A child the runner started on this version always parks with
                # its count; a row without one was not written by it, and is
                # never read as a laxer, legacy measure.
                forged = True
            elif found == "absent":
                used = approval_run_steps(stored) or 0
            else:
                # The larger of the row's count and the transcript's, so a row
                # forged lower than the steps it shows gains nothing.
                assert isinstance(found, int)
                used = max(found, approval_run_steps(stored) or 0)
        steps_ceiling = self._settings(session).get("max_steps_ceiling")
        return {
            "context": kind,
            "mode_steps": mode.max_steps,
            "saved_ceiling": None if kind == "runner" else session.child_ceiling(),
            "context_left": None
            if context is None or kind in ("none", "metadata")
            else context.budget.max_steps - context.ledger.steps,
            "steps_ceiling": steps_ceiling,
            "used": used,
            "tree_left": None,
            "plan_left": None,
            "took": 0,
        }, forged

    def _with_plan_tools(
        self,
        session: Session,
        mode: AgentMode,
        offered: list[HarnessTool],
        scope: tuple[list[str], bool] | None,
    ) -> tuple[list[HarnessTool], dict[str, PlanTool]]:
        """The run's tools with the plan tools added, and the plan tools by name.

        ADDED AFTER the mode's list and its approval gate (G-360). A plan tool
        gates itself -- a draft, a change and an approval pause are approvals
        bound to their own arguments -- so neither the mode's
        ``requires_approval`` nor the host tool policy ever decides one. They
        still pass the authorizer, and a resumed run still offers only what its
        stored approval scope names.
        """
        tools = self._plans.tools(session, mode.name)
        if scope is not None:
            tools = [tool for tool in tools if tool.name in scope[0]]
        if not tools:
            return offered, {}
        names = {tool.name for tool in tools}
        by_name: dict[str, HarnessTool] = {tool.name: tool for tool in tools}
        added = (
            self._authorizer.allowed(session, by_name)
            if self._authorizer is not None
            else list(by_name.values())
        )
        # Gates only for the plan tools the authorizer let through: one its
        # offer policy withheld is a tool this run does not have, and a call to
        # it is answered like a call to any tool that was never offered.
        allowed = {tool.name for tool in added}
        return [tool for tool in offered if tool.name not in names] + added, {
            tool.name: tool for tool in tools if tool.name in allowed
        }

    def _loop(
        self,
        session: Session,
        mode: AgentMode,
        run: RunContext,
        run_id: str,
        provider: str,
        model: str,
        offered: list[HarnessTool],
        called: list[str],
        schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        plan_gates: Mapping[str, PlanTool] | None = None,
        read_rows: int | None = None,
        fallback: FallbackPlan | None = None,
        person_gated: frozenset[str] = frozenset(),
    ) -> AgentResponse:
        """``read_rows``: how many rows the thread held when the run read its
        history; a step recorded at or after that index by another writer
        that waits on approval stops the run before its next model step."""
        thread = session.thread()
        gates = plan_gates or {}
        text = ""
        finish_reason = "stop"

        while True:
            # BEFORE the step, never after. Checking afterwards means the step
            # that broke the limit has already been paid for.
            stop_code = run.ledger.exhaustion_code(run.budget)

            # A person cancelled this run or its tree (G-285): no next step.
            # It ends cancelled, never as a spent budget.
            if stop_code == "cancelled" and run.ledger.cancel_reason == CANCELLED:
                raise HarnessError.run_cancelled()

            if stop_code is not None:
                exhausted = run.ledger.exhaustion(run.budget) or stop_code
                spent = self._finish(
                    session, run_id, called, "budget_exhausted", text, run, exhausted, stop_code
                )
                # The structured path ends a spent run exactly as send() does,
                # in the structured shape, with no document.
                return spent if schema is None else _structured(spent, None)

            # This agent's own ceiling, in the same ledger. Raised rather than
            # finished: a subagent child refused here comes back to its parent
            # as a framed result, and only this agent stops.
            refused = run.agent_stop()
            if refused is not None:
                raise refused

            rows, entries = thread.snapshot()
            # A NESTED PARK (G-387 round 16, the PHP reference's rule): a
            # newer step on this session, written after this run read the
            # thread by anyone else (a tool's own nested send, a host), waits
            # on approval. Another model step here would answer past it and
            # replace the step its caller was just told is waiting, so the
            # run stops instead, before the provider is asked anything.
            self._assert_not_parked_elsewhere(thread, read_rows, run_id, rows, entries)

            renew_turn_leases(run_id)  # before each model step (A10)
            request = LlmRequest(
                system_prompt=mode.system_prompt if system_prompt is None else system_prompt,
                messages=placed_view(rows),
                tools=offered,
                provider=provider,
                model=model,
                provider_options=mode.provider_options,
                schema=schema,
            )
            if run.budget.max_output_tokens_per_call is not None:
                object.__setattr__(
                    request, "_max_output_tokens", run.budget.max_output_tokens_per_call
                )
            answered_by: FallbackBinding | None = None
            if fallback is None:
                # With no plan, history another binding answered still goes
                # out stripped of its own content (G-391.6 F6).
                request = replace(request, messages=portable_for(request.messages, provider, model))
                if run.budget.max_output_tokens_per_call is not None:
                    object.__setattr__(
                        request, "_max_output_tokens", run.budget.max_output_tokens_per_call
                    )
                response = _plain_response(self._client(request))
                run.ledger.record_steps(1)
                run.ledger.record_cost(response.cost_usd, run.agent)
            else:
                response, answered_by = self._attempts(
                    run, run_id, thread, read_rows, request, fallback
                )
            text = response.text
            finish_reason = response.finish_reason

            # A client can hand back arguments it could not parse. Such a call is
            # recorded with none, asks nobody and runs nothing: the model is told.
            # So are arguments whose digest cannot be computed: every decision
            # about a call is recorded with that digest, and one that could not
            # be would fail the call's approval on every later send().
            calls = [_call_input(call) for call in response.tool_calls]
            # The step sealed ONCE, as it will be stored (as_ran): every
            # decision below is made on this row and this row is what is
            # written, so a call it records as unusable (its own arguments,
            # or a provider item carrying ones that cannot be used) never
            # runs. What was checked is what is stored.
            sealed = _sealed_step(response, calls)
            unusable = {
                call.id
                for call in response.tool_calls
                if not _digestible(usable_arguments(call.arguments))
            } | {
                stored["id"]
                for stored in sealed["tool_calls"]
                if isinstance(stored, dict) and stored.get("arguments_malformed") is True
            }
            failed_finish = finish_reason in ("error", "unknown")
            # The host policy is read per call, never cached for the run, so a
            # replacement applies from the next call (G-326).
            auto_allowed: list[ToolCallInput] = []
            gated: list[ToolCallInput] = []
            for call in [] if failed_finish else calls:
                if call.id in unusable:
                    continue
                if call.name in person_gated:
                    # Asked about on the resumed step with no trusted offer
                    # (A2): a person decides this exact call.
                    gated.append(call)
                    continue
                gate = gates.get(call.name)
                if gate is not None:
                    # A plan tool decides for itself, with these arguments
                    # (G-360). The host's call policy first: a call it forbids
                    # records nothing, asks no one, and is refused when it runs.
                    authorized = self._authorizer is None or self._authorizer.allows_call(
                        session, gate, dict(call.arguments)
                    )
                    if gate.requires_approval(dict(call.arguments), authorized):
                        gated.append(call)
                    continue
                if not mode.needs_approval(call.name):
                    continue
                declared = _offered(offered, call.name)
                if declared is not None and self._tool_policy.allows(declared):
                    auto_allowed.append(call)
                else:
                    gated.append(call)
            requests: list[dict[str, Any]] = [
                {
                    "approval_id": f"apr_{uuid.uuid4().hex}",
                    "tool_call_id": call.id,
                    "arguments_format": ARGUMENTS_AS_SENT,
                }
                for call in gated
            ]

            # The next step's request is built from this row, so it keeps what a
            # provider needs sent back: each call's arguments and provider ids,
            # the turn's provider state, and the approvals it is waiting on (G-58).
            answering = schema is not None and not calls
            metadata = (
                {**sealed["additional_content"], "structured": response.structured}
                if answering
                else sealed["additional_content"]
            )
            if answered_by is not None:
                # Which binding answered (G-391.6): only a run with a chain
                # writes it, so no other run's rows change.
                metadata = {**metadata, ANSWERED_BY: answered_by.to_dict()}

            row = assistant_row(response.text, calls, metadata, requests)
            # The calls and items exactly as sealed above, the ones every
            # check read (the thread's own seal of this row is a no-op).
            row["tool_calls"] = sealed["tool_calls"]
            if requests:
                row["harness_tool_names"] = [tool.name for tool in offered]
                # The steps this run has used, children included, and what
                # its allowance leaves (G-387): the facts its resume reads,
                # from the allowance recorded when it began and what its
                # ledger gained since. harness_steps_used is what decides the
                # resume; harness_steps_left is reported, never read.
                at_park = self._at_park(run, run_id)
                if at_park is not None:
                    row["harness_steps_used"] = at_park["used_at_park"]
                    row["harness_steps_left"] = at_park["left_at_park"]
                # What a resume needs to continue this run as the same run.
                if run.agent is not None:
                    row["harness_agent_spend"] = {
                        "cost_usd": run.ledger.agent_cost_usd(run.agent),
                        "unmetered_runs": run.ledger.agent_unmetered_runs(run.agent),
                    }
                if run.binding is not None:
                    row["harness_binding"] = run.binding.to_row()
                    # The shared plan budget the tree spends from, so the child
                    # resumed outside the runner spends from it too (G-366).
                    # Only for a run that belongs to a tree it did not open
                    # (a runner-started child, or a turn continuing a saved
                    # tree): a run that opened its own would otherwise read it
                    # back on its next turn as a tree it was saved with.
                    member = self._trees.member(run_id)
                    if member is not None and member["route"] != "open":
                        spends = member["spends"]
                        plan_ledger = self._plans.ledger_of(run_id) or (
                            self._plans.ledger_of(spends) if isinstance(spends, str) else None
                        )
                        if plan_ledger is not None:
                            row["harness_plan_ledger"] = plan_ledger
                        # And the run tree whose budget a resumed child
                        # continues: the one its membership names.
                        tree = member["tree"]
                        if isinstance(tree, dict):
                            row["harness_tree"] = {"session": tree["session"], "run": tree["run"]}
            written = _record_in_run(thread, [row], run_id)
            # Where this step sits: its own result row names it (G-387 round
            # 15), so the result answers it wherever another writer's row
            # lands before it.
            step_position = written[-1].position if written else 0

            if failed_finish:
                # Refuse, rather than queue, every call so a later resume
                # cannot dispatch a failed response's requests.
                if calls:
                    thread.record(
                        [
                            tool_result_row(
                                [
                                    tool_result_entry(
                                        call, f"Not run: model step failed ({finish_reason})."
                                    )
                                    for call in calls
                                ]
                            )
                        ],
                        run_id,
                    )
                raise HarnessError.model_step_failed(
                    "error" if finish_reason == "error" else "unknown"
                )

            if not calls:
                if schema is not None:
                    # Recorded first, then checked: the exchange happened either
                    # way, and a failure here fails the run through the caller's
                    # except.
                    self._assert_document(schema, response)

                finished = self._finish(session, run_id, called, finish_reason, text, run, None)

                if schema is None:
                    return finished

                return _structured(finished, response.structured)

            # The calls that need nobody run now, as in the reference, and their
            # results are recorded even when the step then stops for a person.
            results: list[dict[str, Any]] = []

            for call in gated:
                self._tool_decision(
                    ToolApprovalAsked, session, run_id, call, _offered(offered, call.name), "person"
                )

            # WRITE-AHEAD for the ungated batch too (G-387 round 16): one
            # started row per call the step runs at once, in ONE write before
            # the first of them runs (the reference's shape, approval id
            # null), so a call that ran and whose results row then failed to
            # write reads INTERRUPTED ("it may have run"), never "not run",
            # and is never given a replaced denial.
            #
            # GUARDED (G-387 round 17): the started rows are written in one
            # write with the check that each call is still open. A row
            # recorded since the step was written (a listener on the approval
            # asked, a host) that replaced the step gave every call its one
            # outcome already: such a call gets no started row and never
            # runs, so it is never "not run" AND run.
            batch = [call for call in calls if call not in gated and call.id not in unusable]
            if batch:
                try:
                    allowed = self._start_batch(thread, run_id, step_position, calls, batch)
                except Exception:
                    # No started row: none of them ran. Each gets its one
                    # honest outcome if that write can be made; else the
                    # resolution row gives it (see the resolver).
                    _quietly(
                        functools.partial(
                            self._not_started, thread, run_id, step_position, calls, batch
                        )
                    )
                    raise
            else:
                allowed = set()

            # The tools that outlast this turn (G-391.6 A): only a call run
            # here, inside the model step, may go pending.
            opened: list[dict[str, Any]] = []
            opener = functools.partial(self._open_pending, session, run, run_id, opened)
            indexes: list[int] = []
            for index, call in enumerate(calls):
                if call in gated:
                    continue

                if call.id not in unusable and id(call) not in allowed:
                    continue  # replaced before it started: its outcome stands

                if (
                    call.id not in unusable
                    and call is not batch[0]
                    and not self._still_open(thread, run_id, step_position, calls, call)
                ):
                    # Answered while an earlier call of the batch ran (G-387
                    # round 18, A19): the row recorded meanwhile is its one
                    # outcome, so it never runs, and no call ever has an
                    # outcome while it is running.
                    continue

                indexes.append(index)
                if call.id in unusable:
                    results.append(
                        tool_result_entry(
                            call, f"Not run: the arguments for {call.name} are not a JSON object."
                        )
                    )
                    continue

                # Checked immediately before each call (G-285), so a cancel
                # that lands while an earlier call of this step runs refuses
                # the rest. A call already running is never interrupted.
                if run.ledger.cancel_requested():
                    results.append(tool_result_entry(call, CANCEL_REFUSAL))
                    continue

                if call in auto_allowed:
                    # Checked again at the moment it would run: a revoke since
                    # the step began refuses it rather than letting it stand.
                    declared = _offered(offered, call.name)
                    if declared is None or not self._tool_policy.allows(declared):
                        self._tool_decision(ToolDenied, session, run_id, call, declared, "policy")
                        results.append(
                            tool_result_entry(
                                call,
                                "Not run: this call needs approval, and the tool policy no longer allows it.",
                            )
                        )
                        continue
                    self._tool_decision(ToolAutoAllowed, session, run_id, call, declared, "policy")

                called.append(call.name)
                results.append(self._invoke(offered, call, opener))

            if opened:
                # The step is HELD, not written: its results wait for the
                # calls that outlast the turn, and the run parks.
                return self._hold(
                    session,
                    run,
                    run_id,
                    step_position,
                    results,
                    indexes,
                    opened,
                    offered,
                    requests,
                    gated,
                    called,
                    text,
                    schema,
                )

            if results:
                _record_in_run(
                    thread, [answering_step(tool_result_row(results), step_position)], run_id
                )

            if requests:
                # A cancel that landed during this step's calls ends the run
                # here instead of parking it (G-285).
                if run.ledger.cancel_requested():
                    raise HarnessError.run_cancelled()
                # FAILS CLOSED. The gated calls have not run, and the requests are
                # in the thread, so a different process can resume after a person
                # answers.
                #
                # From a RE-READ (G-387 round 17): a newer step another writer
                # parked while this step's calls ran (a tool's own nested
                # send) stops the run, as before a model step; and only the
                # approvals still pending are reported, never one a row
                # recorded meanwhile ended.
                after, after_entries = thread.snapshot()
                newest = requested_step(after)
                own_at = _at_position(after, [e.position for e in after_entries], step_position)
                # Unresolved, not only undecided (G-387 round 18, A17): a
                # newer step whose approval a person already decided still
                # waits for the resume that acts on it.
                if (
                    _awaiting(after)
                    and newest is not None
                    and (own_at is None or newest > own_at)
                    and not self._own_step(after_entries, newest, run_id)
                ):
                    raise HarnessError.parked_elsewhere()
                self._plans.after_turn(session)
                self._settle_child(session, run_id)
                self._trees.finished(session, run_id)
                # The approvals still pending once the run's end steps ran
                # (host code among them may record a row), read again.
                now, now_entries = thread.snapshot()
                still = set(pending_approval_ids(now))
                own_now = _at_position(now, [e.position for e in now_entries], step_position)
                if own_now is None or requested_step(now) != own_now:
                    # Its step is no longer the paused one (G-387 round 17,
                    # decision 8 as amended): a row replaced it, so the turn
                    # is not awaiting approval. "replaced" when nothing
                    # waits; "parked_elsewhere" when another step's
                    # approvals do. While its own step is still paused it
                    # stays awaiting approval, listing what is still
                    # undecided (a decision recorded meanwhile is acted on
                    # by the next resume, never reported as replaced).
                    # "parked_elsewhere" whenever another step's approval is
                    # UNRESOLVED, decided or not (G-387 round 18, A17).
                    why = "parked_elsewhere" if _awaiting(now) else "replaced"
                    ended_as, _ = session.end_run(
                        run_id, "completed", {"finish_reason": why, "tool_calls": list(called)}
                    )
                    # A cancel that landed meanwhile ends it cancelled (G-285).
                    if ended_as == "cancelled":
                        raise HarnessError.run_cancelled()
                    ended = AgentResponse(
                        run_id=run_id,
                        text=text,
                        steps=run.ledger.steps,
                        tool_calls=called,
                        finish_reason=why,
                        stopped_because=why,
                    )
                    return ended if schema is None else _structured(ended, None)
                listed = [
                    PendingApproval(
                        id=request["approval_id"],
                        tool=call.name,
                        arguments=dict(call.arguments),
                        tool_call_id=call.id,
                    )
                    for call, request in zip(gated, requests, strict=True)
                    if request["approval_id"] in still
                ]
                parked = AgentResponse(
                    run_id=run_id,
                    text=text,
                    steps=run.ledger.steps,
                    tool_calls=called,
                    finish_reason="awaiting_approval",
                    pending_approvals=listed,
                    decided_awaiting_resume=listed == [],
                )
                # A structured turn that parks answers in the structured shape,
                # with no document yet, as a spent one does.
                return parked if schema is None else _structured(parked, None)

    def _at_park(self, run: RunContext, run_id: str) -> dict[str, Any] | None:
        """The run's allowance as it parks (G-387): the steps it has used,
        children included, and what it leaves. None when the run has no
        recorded allowance."""
        parked_as = self._trees.member(run_id)
        allotted = parked_as.get("allowance") if parked_as is not None else None
        if parked_as is None or not isinstance(allotted, dict):
            return None
        took = run.ledger.steps - int(parked_as["begin_steps"])
        return _allowance({**allotted["facts"], "took": took}, bool(allotted["forged"]))

    def _assert_not_parked_elsewhere(
        self,
        thread: Thread,
        read_rows: int | None,
        run_id: str,
        rows: Sequence[Mapping[str, Any]] | None = None,
        entries: Sequence[ThreadMessage] | None = None,
    ) -> None:
        """The nested-park stop before a model call (G-387 round 16)."""
        if read_rows is None:
            return
        if rows is None or entries is None:
            rows, entries = thread.snapshot()
        # Waiting counts a DECIDED approval whose call has not run yet
        # (G-387 round 18, A18): answering past it would void the
        # person's decision as replaced.
        if _awaiting(rows):
            newest = requested_step(rows)
            if (
                newest is not None
                and newest >= read_rows
                and not self._own_step(entries, newest, run_id)
            ):
                raise HarnessError.parked_elsewhere()

    def _fallback_plan(
        self,
        session: Session,
        mode: AgentMode,
        provider: str,
        model: str,
        run: RunContext,
        run_id: str,
    ) -> FallbackPlan | None:
        """The run's sequential provider fallback (G-391.6), or None when its
        mode lists none or the run narrowed it to none: such a run is exactly
        the run it was before fallback existed.

        Every binding, the primary included, is priced HERE, before the first
        call: an unpriced one refuses the run (``budget_unpriced``) now, never
        at failover."""
        if not mode.fallback:
            return None
        primary = FallbackBinding(provider, model)
        chain = narrowed(mode.fallback, run.fallback, primary)
        if not chain:
            return None
        pricing = self._settings(session).get("pricing")
        for binding in (primary, *chain):
            assert_priced(pricing, binding.provider, binding.model)
        return FallbackPlan(
            primary,
            chain,
            mode.provider_options,
            self.step_retries(session),
            self.fallback_backoff_ms(session),
            self._windows,
            self._timer,
            self._emit,
            {
                "session_key": session.key(),
                "run_id": run_id,
                "parent_run_id": run.parent_run_id,
                "root_run_id": run.root_run_id,
                "harness_agent": session.agent,
            },
            self._settings(session).get("provider_urls"),
        )

    def _attempts(
        self,
        run: RunContext,
        run_id: str,
        thread: Thread,
        read_rows: int | None,
        request: LlmRequest,
        fallback: FallbackPlan,
    ) -> tuple[LlmResponse, FallbackBinding]:
        """One model step, attempted on the run's binding and then, on an
        availability failure, on the next binding the host listed (G-391.6).

        SEQUENTIAL. Every attempt is a model step to the ledger: admitted
        (the run's step, cost, time and cancel gate, the agent's ceiling and
        the nested-park stop, the first attempt's by the loop), counted, and
        charged what its client reported, so a fallback never resets a
        budget. A step falls back only when the failure is an availability
        failure, the run was not cancelled, and the step's cap
        (``step_retries``) is not reached. The harness runs no tool during an
        attempt (the step's calls run after its answer); that no CLIENT can
        either is G-470's (``request.tools`` carries descriptors only).
        Otherwise the ORIGINAL failure is raised."""
        attempted: list[FallbackBinding] = []
        while True:
            if attempted:
                stop = run.ledger.exhaustion_code(run.budget)
                if stop is not None:
                    reason = (
                        "it was cancelled"
                        if stop == "cancelled"
                        else run.ledger.exhaustion(run.budget) or stop
                    )
                    raise HarnessError.run_not_permitted(f"This run may not proceed: {reason}.")
                refused = run.agent_stop()
                if refused is not None:
                    raise refused
                self._assert_not_parked_elsewhere(thread, read_rows, run_id)
            binding = fallback.current
            attempted.append(binding)
            sent = fallback.request_for(request, binding)
            if request.max_output_tokens is not None:
                object.__setattr__(sent, "_max_output_tokens", request.max_output_tokens)
            run.ledger.record_steps(1)
            try:
                response = _plain_response(self._client(sent))
            except Exception as failure:
                if (
                    fallback.next(
                        failure,
                        request.messages,
                        attempted,
                        run.ledger.cancelled,
                    )
                    is None
                ):
                    raise
                continue
            run.ledger.record_cost(response.cost_usd, run.agent)
            fallback.answered(binding, response.rate_limits)
            return response, binding

    @staticmethod
    def _own_step(entries: Sequence[ThreadMessage], index: int, run_id: str) -> bool:
        """Whether the step at ``index`` of the thread's rows is one this run
        recorded itself: a row the HARNESS wrote (G-387 round 17, ONE TRUST
        SIGNAL) under this run's id, read from the same snapshot as the rows.
        A run id alone is never a trust signal: a host or a tool may record a
        row under the running turn's own id, and that step is not this
        run's, so it stops the run like any other writer's."""
        return (
            0 <= index < len(entries)
            and entries[index].written_by_harness
            and entries[index].run_id == run_id
        )

    @staticmethod
    def _still_open(
        thread: Thread,
        run_id: str,
        position: int,
        calls: Sequence[ToolCallInput],
        call: ToolCallInput,
    ) -> bool:
        """Whether ``call`` of the step at thread ``position`` has no outcome
        yet among the rows its step owns, read UNDER the thread's lock (and
        the run's lease) right before it runs (G-387 round 18, A19). Writes
        nothing."""
        found: list[bool] = []

        def check(rows: list[dict[str, Any]], positions: list[int]) -> list[dict[str, Any]] | None:
            at = _at_position(rows, positions, position)
            index = next(i for i, c in enumerate(calls) if c is call)
            found.append(
                at is not None
                and index not in call_results(step_calls(rows[at]), owned_rows(rows, at))
            )
            return None

        _record_in_run(thread, [], run_id, check)
        return found == [True]

    @staticmethod
    def _start_batch(
        thread: Thread,
        run_id: str,
        position: int,
        calls: Sequence[ToolCallInput],
        batch: Sequence[ToolCallInput],
    ) -> set[int]:
        """Record the started rows of the step's ungated ``batch`` (the step
        at thread ``position``, its calls ``calls`` in order), in ONE write
        with the check that each is still open: no outcome among the rows its
        step owns and not started already (G-387 round 17). The ``id()`` of
        each call the write started; any other must not run."""
        started: set[int] = set()

        def rows_for(
            rows: list[dict[str, Any]], positions: list[int]
        ) -> list[dict[str, Any]] | None:
            at = _at_position(rows, positions, position)
            if at is None:
                return None
            done = set(call_results(step_calls(rows[at]), owned_rows(rows, at)))
            busy = set(started_calls(rows, at))
            out: list[dict[str, Any]] = []
            for call in batch:
                index = next(i for i, c in enumerate(calls) if c is call)
                if index in done or index in busy:
                    continue
                started.add(id(call))
                out.append(started_row({"id": call.id, "name": call.name}, None, position))
            return out or None

        _record_in_run(thread, [], run_id, rows_for)
        return started

    @staticmethod
    def _not_started(
        thread: Thread,
        run_id: str,
        position: int,
        calls: Sequence[ToolCallInput],
        batch: Sequence[ToolCallInput],
    ) -> None:
        """Answer each call of ``batch`` that still has no outcome and no
        started row with :data:`NOT_STARTED_RESULT`, in one guarded write."""

        def rows_for(
            rows: list[dict[str, Any]], positions: list[int]
        ) -> list[dict[str, Any]] | None:
            at = _at_position(rows, positions, position)
            if at is None:
                return None
            done = set(call_results(step_calls(rows[at]), owned_rows(rows, at)))
            busy = set(started_calls(rows, at))
            entries = [
                tool_result_entry(call, NOT_STARTED_RESULT)
                for call in batch
                if next(i for i, c in enumerate(calls) if c is call) not in done | busy
            ]
            if not entries:
                return None
            return [answering_step(tool_result_row(entries), position)]

        _record_in_run(thread, [], run_id, rows_for)

    def _record_new_message(self, session: Session, run_id: str, turn: dict[str, Any]) -> None:
        """A new message's user row, in ONE write (G-404): any earlier step a
        later one replaced with calls left without an outcome (a thread the
        0.5.x line wrote) gets its denials first, then the paused step's
        denials and the row itself (see :meth:`Thread.record`), all read and
        written inside the thread's own lock.

        It never waits on the session lock a resume holds (G-387 round 15): a
        call that resume is running has its started row, so it is
        answered-in-progress and gets no denial; nothing else of the step
        runs once this row is in."""
        thread = session.thread()

        def rows_to_write(rows: list[dict[str, Any]], positions: list[int]) -> list[dict[str, Any]]:
            earlier = replaced_earlier_steps(rows)
            return [*(replaced_step_row(positions[at], calls) for at, calls in earlier), turn]

        _record_in_run(thread, [turn], run_id, rows_to_write)

    def _resolve_approvals(
        self,
        session: Session,
        mode: AgentMode,
        offered: list[HarnessTool],
        run_id: str,
        called: list[str],
        legacy_diagnostic_emitted: bool,
        history: list[dict[str, Any]] | None = None,
        unsupplied_in: Callable[[list[dict[str, Any]]], Unsupplied] | None = None,
        judged: tuple[int | None, dict[str, Any] | None] | None = None,
        run: RunContext | None = None,
        resumes: str | None = None,
    ) -> list[HarnessTool]:
        """Act on the decisions recorded for the last turn that stopped for a person.

        The model is NOT asked again. Asked again, a provider issues the call
        afresh under a new id, and a decision recorded against the old one never
        matches. The calls that stopped the run are answered where they are:

        - approved: run, once;
        - denied: the reason, as the result the model sees;
        - no decision: refused, "No approval response provided". Record every
          decision before resuming.

        A call that already has a result is done and never runs again, whatever
        its decision says. The results are recorded as one tool result row
        holding every result and decision for the turn, as the reference writes
        it.
        """
        # A read without the lock first: nearly every send() has nothing to
        # resolve and should not wait on the session lock to find that out.
        # ``history``: the rows the run already read, when nothing was
        # written since (a resume): no second read (G-387 round 16).
        first = session.thread().rows() if history is None else history
        if (
            resumes is None
            and self._unresolved(session, mode, first) is None
            and not replaced_earlier_steps(first)
        ):
            return list(offered)

        # Then under the session lock, reading again inside it. Two workers
        # resuming the same session at once would otherwise both find the
        # approved call with no result, and both run it. The second now waits,
        # finds the result the first recorded, and runs nothing. If it cannot get
        # the lock it raises, and nothing runs.
        options = self._settings(session)
        seconds = options.get("lock_ttl", _RESOLUTION_LOCK_SECONDS)

        def resolve(live: Session) -> list[HarnessTool]:
            thread = live.thread()
            # An earlier step a later one replaced, left with calls that have
            # no outcome (a thread the 0.5.x line wrote): each gets its one
            # denial first, and nothing of it runs (G-387 round 13).
            # ONE read of the thread for everything the answer needs (G-387
            # round 16): the rows, their positions and run ids together.
            stored, entries = thread.snapshot()
            # The resume of a settled step (``resumes``) answers nothing
            # unless the thread is still that run's: its rows the last ones,
            # no call left without an outcome, no earlier step left
            # unanswered. Its run has begun by now, so it ends failed
            # ``run_live``, with no row written.
            if resumes is not None and (
                not _ends_with_run(stored, entries, resumes)
                or self._unresolved(live, mode, stored) is not None
                or replaced_earlier_steps(stored)
            ):
                raise HarnessError.run_live()
            # The step the resume judged without the lock must be the one
            # held now (the same place, the same row): one any writer
            # recorded since is never answered on a judgement made about
            # other rows. Refused before anything is written.
            if judged is not None and _judged_step(_without_copied_rows(stored)) != judged:
                # Unless nothing is left to answer: no step is paused now and
                # every call has its outcome (another worker's resume of the
                # same step finished meanwhile). Nothing runs, as before.
                if (
                    requested_step(_without_copied_rows(stored)) is not None
                    or self._unresolved(live, mode, stored) is not None
                    or replaced_earlier_steps(stored)
                ):
                    raise HarnessError.offer_unverifiable()
                return list(offered)
            earlier = replaced_earlier_steps(stored)
            if earlier:
                _record_in_run(
                    thread,
                    [replaced_step_row(entries[at].position, calls) for at, calls in earlier],
                    run_id,
                )
                stored, entries = thread.snapshot()
            work = self._unresolved(live, mode, stored)

            if work is None:
                return list(offered)
            step = last_tool_step(stored)
            position = entries[step].position if step is not None else 0
            return answer(live, thread, work, position, stored, entries)

        def answer(
            live: Session,
            thread: Thread,
            work: _Unresolved,
            position: int,
            stored: list[dict[str, Any]],
            entries: list[ThreadMessage],
        ) -> list[HarnessTool]:

            calls, results, decisions, approval_ids, scope, ambiguous, repeated, indexes = work
            # The WHOLE judgement, made again from the rows read under the
            # lock, as the unlocked read made it: whether the step can only
            # be denied, and which of its calls were unsupplied. A step that
            # can only be denied and holds no denial now is refused, with
            # nothing written.
            view = _without_copied_rows(stored)
            deny_only = _only_deniable(view)
            if deny_only and not _denies(work):
                raise HarnessError.offer_unverifiable()
            unsupplied = unsupplied_in(view) if unsupplied_in is not None else None
            # A step a row in the thread already superseded, never answered
            # for it (a thread the 0.5.x line wrote): each call with no
            # result gets its one replaced-step denial (G-387 round 13).
            # The owning runs come only from rows the harness wrote (G-387
            # round 16): a run id a caller passed never makes a row a run's.
            superseded = step_superseded(
                list(
                    zip(
                        stored,
                        [entry.run_id if entry.written_by_harness else None for entry in entries],
                        strict=True,
                    )
                )
            )
            # Bind calls, decisions and scope from the same locked snapshot.
            # A concurrent narrower approval also bounds the continuation.
            if scope is not None and scope[1] and not legacy_diagnostic_emitted:
                logging.getLogger(__name__).warning(
                    "Pending approval has no valid stored tool scope; offering the requested tools only."
                )
            bounded = [tool for tool in offered if scope is not None and tool.name in scope[0]]
            resolved: list[tuple[int, dict[str, Any]]] = []
            unusable = unusable_stored_calls(stored) | {
                row["id"] for row in calls if not _digestible(row["arguments"])
            }

            for row, approval_id, index in zip(calls, approval_ids, indexes, strict=True):
                call = ToolCallInput(
                    id=row["id"],
                    name=row["name"],
                    arguments=row["arguments"],
                    result_id=row["result_id"],
                )
                decision = decisions.get(approval_id) if approval_id is not None else None

                declared = _offered(bounded, call.name)
                if superseded:
                    self._tool_decision(ToolDenied, live, run_id, call, declared, "policy")
                    resolved.append((index, tool_result_entry(call, SUPERSEDED_RESULT)))
                elif repeated:
                    # A repeated id cannot say which decision answers which
                    # call, so none of the step's gated calls runs (G-392).
                    self._tool_decision(ToolDenied, live, run_id, call, declared, "policy")
                    resolved.append((index, tool_result_entry(call, REPEATED_CALL_ID)))
                elif unsupplied is not None and unsupplied(call.name, call.id, approval_id):
                    # Listed by the mode, supplied by nothing (G-472 E2): its
                    # one outcome, whatever was decided; it never runs.
                    self._tool_decision(ToolDenied, live, run_id, call, declared, "policy")
                    resolved.append((index, tool_result_entry(call, NOT_OFFERED_RESULT)))
                elif deny_only and decision is not None and decision["approved"]:
                    # A step with no offer record the harness can verify can
                    # only be denied: an approval on it never runs its call.
                    self._tool_decision(ToolDenied, live, run_id, call, declared, "policy")
                    resolved.append((index, tool_result_entry(call, UNVERIFIABLE_RESULT)))
                elif decision is not None and decision["approved"] and call.id in unusable:
                    resolved.append(
                        (
                            index,
                            tool_result_entry(
                                call,
                                f"Not run: the arguments for {call.name} are not a JSON object.",
                            ),
                        )
                    )
                elif decision is not None and decision["approved"] and call.id in ambiguous:
                    # Stored by 0.5.2 or earlier with no marker. Not run, and
                    # recorded without arguments; the model is told to call
                    # again, and a new call is a new approval for the person.
                    cleared = ToolCallInput(
                        id=call.id, name=call.name, arguments={}, result_id=call.result_id
                    )
                    self._tool_decision(
                        ToolApprovalExpired, live, run_id, cleared, declared, "policy"
                    )
                    resolved.append(
                        (index, tool_result_entry(cleared, _approval_expired(call.name)))
                    )
                elif (
                    decision is not None
                    and decision["approved"]
                    and run is not None
                    and run.ledger.cancel_requested()
                ):
                    # A person cancelled the run before this call started
                    # (G-285): never run, and the refusal is its one outcome.
                    resolved.append((index, tool_result_entry(call, CANCEL_REFUSAL)))
                elif decision is not None and decision["approved"]:
                    # WRITE-AHEAD (G-387 round 15): the started row first, in
                    # one write with the check that the call is still open. A
                    # superseding row recorded before it has denied the call,
                    # so it does not run; one recorded after it leaves the
                    # call answered-in-progress, and its result below pairs to
                    # it wherever it lands.
                    refused = self._start_call(thread, run_id, position, row, approval_id, index)
                    if refused is not None:
                        # Not the call the person was shown, no longer open,
                        # or denied since: never run, and this its one
                        # outcome unless it has one already (left out below).
                        if refused != NOT_THE_APPROVED_CALL:
                            self._tool_decision(ToolDenied, live, run_id, call, declared, "person")
                        resolved.append((index, tool_result_entry(call, refused)))
                        continue
                    self._tool_decision(ToolApproved, live, run_id, call, declared, "person")
                    entry, ran = self._run_approved(bounded, call)
                    if ran:
                        # Only a call that was invoked is reported as called;
                        # one refused instead (not offered, not authorized) is
                        # not.
                        called.append(call.name)
                    resolved.append((index, entry))
                elif decision is None:
                    self._tool_decision(ToolDenied, live, run_id, call, declared, "person")
                    resolved.append(
                        (index, tool_result_entry(call, "No approval response provided"))
                    )
                else:
                    self._tool_decision(ToolDenied, live, run_id, call, declared, "person")
                    resolved.append(
                        (
                            index,
                            tool_result_entry(
                                call, decision["reason"] or "User denied tool execution"
                            ),
                        )
                    )

            def answer_row(
                rows: list[dict[str, Any]], positions: list[int]
            ) -> list[dict[str, Any]] | None:
                # Read in the answer's own write. EXACTLY ONE STORED OUTCOME
                # PER CALL (G-387 round 15): every result the step already
                # holds is left out (its earlier results, and a denial a
                # superseding row gave a call meanwhile).
                at = _at_position(rows, positions, position)
                every = [*results, *(entry for _, entry in resolved)]
                if at is not None:
                    every.extend(
                        _never_started(
                            rows,
                            at,
                            {index for index, _ in resolved},
                            unsupplied,
                        )
                    )
                entries = new_results(rows, at, every) if at is not None else every
                row = tool_result_row(entries, list(decisions.values()))
                if superseded:
                    row[SUPERSEDED] = {
                        "approval_ids": list(
                            dict.fromkeys(approval for approval in approval_ids if approval)
                        )
                    }
                if not row["tool_results"] and not row["tool_approval_responses"]:
                    return None
                return [answering_step(row, position) if row["tool_results"] else row]

            _record_in_run(thread, [], run_id, answer_row)
            return bounded

        wait = options.get("lock_wait", _RESOLUTION_WAIT_SECONDS)
        resolving = _RESOLVING.get() or {}
        token = _RESOLVING.set({**resolving, session.key(): (seconds, wait)})
        try:
            return session.lock(resolve, seconds, wait)
        finally:
            _RESOLVING.reset(token)

    @staticmethod
    def _start_call(
        thread: Thread,
        run_id: str,
        position: int,
        call: Mapping[str, Any],
        approval_id: str | None,
        index: int,
    ) -> str | None:
        """Record the started row for the call at ``index`` of the step at
        thread ``position`` (G-387 round 15), in one write with the check
        that the call is still open (no outcome among the rows its step owns,
        not started already). None when it started; else, writing nothing,
        the call's one outcome, which says why it must not run:
        :data:`START_DENIED` when the decision that stands is a denial
        (G-387 round 17), else :data:`NOT_THE_APPROVED_CALL`."""
        started: list[bool] = []
        denied: list[str] = []

        def row_for(
            rows: list[dict[str, Any]], positions: list[int]
        ) -> list[dict[str, Any]] | None:
            at = _at_position(rows, positions, position)
            if at is None or index in started_calls(rows, at):
                return None
            if index in call_results(step_calls(rows[at]), owned_rows(rows, at)):
                return None
            # Its own request must BIND it (item 7): the tool name and the
            # arguments the person was shown, as stored and as held here.
            own: Mapping[str, Any] | None = next(
                (r for r, c in step_requests(rows, at) if c == index), None
            )
            if own is None and not _dicts_of(rows[at].get("tool_approval_requests")):
                own = {}  # 0.1.0: the requests are rows of their own, unbound
            if own is None or not binds(own, step_calls(rows[at])[index], call.get("arguments")):
                return None
            # And its approval must still STAND (G-387 round 16): a denial
            # recorded by any channel since the resolver read its decisions
            # (a host's raw row while an earlier call ran) refuses it here,
            # in the same write as the started row, so it never runs.
            standing = standing_decisions(rows).get(approval_id or "")
            if approval_id is not None and (standing is None or standing["approved"] is not True):
                if standing is not None:
                    denied.append(START_DENIED)
                return None
            started.append(True)
            return [started_row(call, approval_id or "", position)]

        _record_in_run(thread, [], run_id, row_for)
        if started:
            return None
        return denied[0] if denied else NOT_THE_APPROVED_CALL

    @staticmethod
    def _unresolved(
        session: Session, mode: AgentMode, stored: list[dict[str, Any]] | None = None
    ) -> _Unresolved | None:
        """The gated calls of the last tool-calling turn that have no result
        yet, each with the approval id of its OWN request (or None), the
        results the turn already has (one per call, in call order), and
        whether the turn repeats a call id (G-392).

        Results are matched to calls BY POSITION (G-387 round 13), never
        through a map keyed by call id: a gated call that shares its id with
        an ungated call that already ran is still pending, so a resume denies
        it and a runner start ends it with its own approval."""
        rows = session.thread().rows() if stored is None else stored
        view = thread_view(rows)
        index = next(
            (
                i
                for i in range(len(view) - 1, -1, -1)
                if view[i]["type"] == "assistant" and view[i]["tool_calls"]
            ),
            None,
        )

        if index is None:
            return None

        assistant = view[index]
        # The same step as stored: its results are read from the stored rows,
        # which the view folds by call id.
        at = last_tool_step(rows)
        if at is None:  # never: the view's step is the stored one (G-408)
            return None
        answered = call_results(assistant["tool_calls"], step_rows(rows, at))
        results = [answered[i] for i in sorted(answered)]
        # Which decision counts comes from the stored rows, the FIRST recorded
        # for an approval id standing; the view folds later over earlier. A
        # decision applies ONLY to the step whose approvals were requested,
        # selected by the one rule every decision reader uses (G-397): when
        # the step this resolves is not that step (a row recorded after the
        # park ended it), none of its calls is acted on as decided.
        decisions = first_decisions(rows) if requested_step(rows) == at else {}
        # Each request paired with its own call by position, never through a
        # map keyed by call id, where the last request under a repeated id
        # would answer every call carrying it (G-392); and never with a call
        # the step ran at once (G-387 round 13).
        # Only the requests this step asked FIRST (G-408): a copy repeating
        # an earlier step's approval id asks for nothing.
        stored_pairs = step_requests(rows, at)
        requested: dict[int, str] = {
            call: request["approval_id"]
            for request, call in stored_pairs
            if call is not None and isinstance(request.get("approval_id"), str)
        }
        if (
            not _dicts_of(rows[at].get("tool_approval_requests"))
            and (assistant["tool_approval_requests"])
        ):
            # Requests kept in rows of their own (0.1.0): paired on the view.
            requested = {
                call: request["approval_id"]
                for request, call in paired_requests(assistant)
                if call is not None
            }

        # A call that has a result is DONE, whatever its decision says. So is
        # one the resolver STARTED (G-387 round 15): running, or interrupted,
        # it may have run, and it never runs again. A call that needs nobody
        # is not this method's to run.
        busy = started_calls(rows, at)
        pending = [
            (row, requested.get(index), index)
            for index, row in enumerate(assistant["tool_calls"])
            if index not in answered
            and index not in busy
            and (index in requested or mode.needs_approval(row["name"]))
        ]

        if not pending:
            return None

        return (
            [row for row, _, _ in pending],
            results,
            decisions,
            [approval_id for _, approval_id, _ in pending],
            approval_tool_scope(rows),
            ambiguous_calls(assistant),
            repeats_call_ids(assistant),
            [index for _, _, index in pending],
        )

    @classmethod
    def _run_approved(
        cls, offered: Sequence[HarnessTool], call: ToolCallInput
    ) -> tuple[dict[str, Any], bool]:
        """Run a call a person approved, or record why it could not run, and
        say whether it was invoked.

        Recorded rather than raised. Resolution runs at the start of every
        send(), so a call that raises here, because its tool is no longer
        offered to this run or the authorizer now refuses it, would raise again
        on every later send(), and the session could never move on. The approval
        stands, but the call does not run.
        """
        if not any(tool.name == call.name for tool in offered):
            return (
                tool_result_entry(call, f"Not run: {call.name} is not available to this run."),
                False,
            )

        try:
            return cls._invoke(offered, call), True
        except HarnessError as error:
            if harness_code(error) == "call_not_authorized":
                return (
                    tool_result_entry(
                        call, f"Not run: this call to {call.name} is not authorized."
                    ),
                    False,
                )
            raise

    @staticmethod
    def _invoke(
        offered: Sequence[HarnessTool],
        call: ToolCallInput,
        opener: Callable[[ToolCallInput, PendingTool], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run one call. ``opener`` is given only inside a model step: a tool
        that returns :func:`~prism_harness.pending_tools.pending_tool` anywhere
        else is refused with a fixed text, and its ``start`` never runs."""
        tool = next((candidate for candidate in offered if candidate.name == call.name), None)

        if tool is None:
            raise HarnessError.tool_not_available(
                call.name, [candidate.name for candidate in offered]
            )

        try:
            renew_turn_leases()  # before each tool (A10)
            result = tool.handle(dict(call.arguments))
        except HarnessError as error:
            # A refused call propagates. A refusal fed back to the model reads
            # as a retryable failure, which is the opposite of a guard.
            if harness_code(error) == "call_not_authorized":
                raise

            return tool_result_entry(call, f"The tool failed: {_text_of(error)}")
        except Exception as error:  # noqa: BLE001 - a tool is someone else's code
            # A failed tool is a RESULT, not a crashed run: the model can often
            # recover, and losing the whole turn to one bad call is worse.
            return tool_result_entry(call, f"The tool failed: {_text_of(error)}")

        if isinstance(result, PendingTool):
            return tool_result_entry(call, NOT_HERE) if opener is None else opener(call, result)
        # A result that cannot be recorded is the tool's failure too, written
        # down as exactly the refusal (the value never kept). Escaping here
        # would leave every call resolved before it unrecorded, to run again
        # on the next resume.
        try:
            text = _result_text(result)
        except _ResultRefused as refused:
            return tool_result_entry(call, refused.text)
        return tool_result_entry(call, text)

    # -- tools that outlast their turn (G-391.6 A) -------------------------------

    def _pending_now(self) -> int:
        return int(self._pending_clock()) if self._pending_clock is not None else int(time.time())

    def _locks(self, session: Session, wait: float | None = None) -> tuple[float, float]:
        options = self._settings(session)
        return (
            options.get("lock_ttl", _RESOLUTION_LOCK_SECONDS),
            options.get("lock_wait", _RESOLUTION_WAIT_SECONDS) if wait is None else wait,
        )

    def _open_pending(
        self,
        session: Session,
        run: RunContext,
        run_id: str,
        opened: list[dict[str, Any]],
        call: ToolCallInput,
        pending: PendingTool,
    ) -> dict[str, Any]:
        """A call of run ``run_id`` returned a pending value: record it
        DURABLY, then start it with a fresh capability, once. The capability
        lives only in this frame and ``start``'s argument; the record keeps
        its hash. Returns the call's marked result (the nonce only)."""
        refusal = refusal_of(pending)
        if refusal is not None:
            return tool_result_entry(call, refusal)
        # A run cancelled by now (a tool earlier in the step, or this tool's
        # own handler; by the host, or by a person's durable cancel from any
        # process) starts no job and keeps no record (round 3, F1).
        if _stopped(run):
            return tool_result_entry(call, RUN_CANCELLED)
        deadline = pending.deadline_seconds
        assert isinstance(deadline, int)
        # The capability lives in ONE place, a list cleared on every exit of
        # this frame (F2): a traceback taken later, frame locals included,
        # reads an empty list.
        nonce, secret, hashed = _minted()
        entry: dict[str, Any] = {
            "id": nonce,
            "hash": hashed,
            "tool_call_id": None,
            "tool_name": call.name,
            "deadline_at": self._pending_now() + deadline,
            "handle": pending.handle,
            "status": "starting",
            "output": None,
        }

        def write(live: Session) -> bool:
            record = live.pending_tool_record()
            if record is not None and record.get("run_id") != run_id:
                if record.get("held"):
                    return False
                record = None  # a run that died before holding its step
            record = record or {"run_id": run_id, "held": [], "calls": []}
            record["calls"] = [*calls_of(record), dict(entry)]
            live.put_pending_tool_record(record)
            return True

        forget = functools.partial(_forget_pending, session, nonce, *self._locks(session))
        try:
            # DURABLE BEFORE THE JOB STARTS.
            if not session.lock(write, *self._locks(session)):
                return tool_result_entry(call, NOT_HERE)
            # Again right before the job starts: a cancel between the write
            # and here starts nothing, and the entry is dropped.
            if _stopped(run):
                secret.clear()
                _quietly(forget)
                return tool_result_entry(call, RUN_CANCELLED)
            pending.start(secret[0])
        except Exception:  # noqa: BLE001 - its text is never read: it may carry the capability
            # start may have dispatched the job before it raised (round 3,
            # F4): the interrupted text, never "Not run".
            secret.clear()
            _quietly(forget)
            return tool_result_entry(call, INTERRUPTED_RESULT)
        except BaseException as stop:  # noqa: BLE001 - re-raised, stripped
            # Host code stopping the process: it propagates, but stripped of
            # anything start put in it (its message, its frames, its chain).
            secret.clear()
            _quietly(forget)
            raise _stripped_stop(stop) from None
        finally:
            secret.clear()
        opened.append(entry)
        return tool_result_entry(call, MARKER + nonce)

    def _hold(
        self,
        session: Session,
        run: RunContext,
        run_id: str,
        position: int,
        results: list[dict[str, Any]],
        indexes: list[int],
        opened: list[dict[str, Any]],
        offered: Sequence[HarnessTool],
        requests: list[dict[str, Any]],
        gated: list[ToolCallInput],
        called: list[str],
        text: str,
        schema: dict[str, Any] | None,
    ) -> AgentResponse:
        """Park the run on the step's pending calls (G-391.6 A): the step's
        results, marked where a call is pending, are HELD in the record
        rather than written; the claimed tasks are held; the run's status is
        ``awaiting_tool``; ``run.awaiting_tool`` is emitted, never
        ``run.finished``."""
        by_nonce = {entry["id"]: entry for entry in opened}
        marked = [
            (str(result["result"])[len(MARKER) :], str(result["tool_call_id"]))
            for result in results
            if isinstance(result.get("result"), str)
            and result["result"].startswith(MARKER)
            and result["result"][len(MARKER) :] in by_nonce
        ]

        resume = self._resume_facts(run, run_id)

        def change(live: Session) -> list[dict[str, Any]]:
            record = live.pending_tool_record()
            if record is None or record.get("run_id") != run_id:
                record = {"run_id": run_id, "held": [], "calls": []}
            calls = calls_of(record)
            stored = {call.get("id"): call for call in calls}
            held: list[dict[str, Any]] = []
            for nonce, call_id in marked:
                found = stored.get(nonce)
                if found is None:
                    # Its entry was dropped meanwhile: written again from what
                    # this run recorded (the hash only).
                    found = dict(by_nonce[nonce])
                    calls.append(found)
                found["tool_call_id"] = call_id
                if found.get("status") == "starting":
                    found["status"] = "pending"
                held.append(dict(found))
            record.update(
                {
                    "calls": calls,
                    "held": [answering_step(tool_result_row(results), position)],
                    "step_position": position,
                    "call_indexes": list(indexes),
                    "asks": bool(requests),
                    "child": run.parent_run_id is not None,
                    "tool_names": [tool.name for tool in offered],
                    "resume": resume,
                }
            )
            live.put_pending_tool_record(record)
            return held

        held = session.lock(change, *self._locks(session))
        deadlines = [deadline_of(call) for call in held] or [self._pending_now()]
        call_ids = [str(call.get("tool_call_id")) for call in held]
        # The session's claimed tasks wait with the turn: never reclaimed or
        # lease-expired while their tool runs outside it.
        # Only claims this run can answer for (F11): those held by a worker
        # its own complete_task tool acts as. Until the latest deadline.
        workers = {tool.worker for tool in offered if isinstance(tool, TaskCompletionTool)}
        session.tasks().hold_claimed(
            run_id, call_ids[0] if call_ids else None, max(deadlines), workers
        )
        if not session.await_tool(run_id, called):
            # A cancel reached the run while its step ran (G-285): it never
            # parks. Its held calls settle as cancelled first (each started,
            # so each may have run), then the run ends cancelled as any
            # cancelled run does.
            events: list[PendingToolSettled] = []
            try:
                _collecting_settled(
                    lambda: session.lock(
                        functools.partial(_cancel_held_of, run_id=run_id),
                        *self._locks(session),
                    ),
                    events,
                )
            finally:
                for event in events:
                    self._emit(event)
            raise HarnessError.run_cancelled()
        self._plans.after_turn(session)
        self._settle_child(session, run_id)
        self._trees.finished(session, run_id)
        self._emit(
            RunAwaitingTool(
                session_key=session.key(),
                run_id=run_id,
                parent_run_id=run.parent_run_id,
                root_run_id=run.root_run_id,
                tool_call_ids=tuple(call_ids),
                deadline_at=min(deadlines),
                at=_now(),
                harness_agent=session.agent,
            )
        )
        still = set(pending_approval_ids(session.thread().rows()))
        parked = AgentResponse(
            run_id=run_id,
            text=text,
            steps=run.ledger.steps,
            tool_calls=called,
            finish_reason="awaiting_tool",
            pending_approvals=[
                PendingApproval(
                    id=request["approval_id"],
                    tool=call.name,
                    arguments=dict(call.arguments),
                    tool_call_id=call.id,
                )
                for call, request in zip(gated, requests, strict=True)
                if request["approval_id"] in still
            ],
            awaiting_tool=[
                {key: view[key] for key in ("tool_call_id", "tool_name", "deadline_at", "handle")}
                for view in pending_view({"calls": held})
            ],
        )
        return parked if schema is None else _structured(parked, None)

    def _resume_facts(self, run: RunContext, run_id: str) -> dict[str, Any] | None:
        """What an automatic resume needs to continue this run as the SAME
        run (R1): the named agent it spends as (``agent``), the steps and
        cost it has left (the offer is the record's ``tool_names``), and,
        for this port's allowance, the steps it used and its agent's spend.
        ``actor`` is who the turn ran as, kept for the host to read and never
        read back: a resumed turn runs as whoever settled its last call. None when the run's context is
        not the runtime's own (a host context, a child, a fallback
        narrowing) or it has no recorded allowance: such a turn is settled
        and the resume left to the host."""
        member = self._trees.member(run_id)
        at_park = self._at_park(run, run_id)
        if (
            member is None
            or member.get("context_kind") != "none"
            or run.parent_run_id is not None
            or run.fallback is not None
            or at_park is None
        ):
            return None
        cost = run.ledger.remaining_cost(run.budget)
        return {
            "agent": run.agent,
            "actor": _RUN_ACTOR.get(),
            "steps_left": max(0, int(at_park["left_at_park"])),
            "cost_left": cost,
            "steps_used": int(at_park["used_at_park"]),
            "agent_spend": (
                {
                    "cost_usd": run.ledger.agent_cost_usd(run.agent),
                    "unmetered_runs": run.ledger.agent_unmetered_runs(run.agent),
                }
                if run.agent is not None
                else None
            ),
        }

    def complete_tool(
        self, session: Session, capability: str, output: object, *, actor: str = "host"
    ) -> CompleteOutcome:
        """Complete a tool that outlasted its turn, with the capability its
        ``start`` was handed and the job's output (a string, or anything
        JSON-encodable).

        ``unknown`` for a malformed, forged, guessed or another session's
        capability (nothing is written); ``already_done`` for a call settled
        before; ``expired`` when its deadline had passed (its result is then
        the deadline error); ``ok`` otherwise. Once every pending call of the
        step is settled the step is recorded, the held tasks return to their
        worker, and the turn resumes as an empty-prompt send (unless the step
        also asks a person, or the run is a subagent child's). A resume that
        fails is reported by class and swallowed: the result stays recorded.

        Who may complete is the application's decision: the capability is the
        only proof this package asks for.

        WHO COMPLETED THE CALL is ``actor``, and only that: the host
        authenticates whoever calls this and names them here (``host``, the
        default, names nobody). It is stamped on the call and announced as
        ``run.pending_tool_settled``'s ``completed_by``; a completion after
        the deadline completed nothing and is the host's, as is a call a
        cancel settled. Never a value the output, the job or the stored
        record asserts. An actor that is not a non-empty plain ``str`` is
        refused before anything is read or written."""
        by = _completing_actor(actor)
        # Who the resumed turn runs as: the completer, unless the call this
        # completion settled last expired (then nobody).
        resumer: list[str | None] = [None if by == _HOST_ACTOR else by]
        if not well_formed(capability):
            return CompleteOutcome.UNKNOWN
        if isinstance(output, PendingTool):
            raise TypeError("A pending tool's output cannot itself be pending.")
        text = output if isinstance(output, str) else json.dumps(output)
        now = self._pending_now()

        closed: list[str] = []

        def change(live: Session) -> tuple[CompleteOutcome, dict[str, Any] | None]:
            record = live.pending_tool_record()
            index = call_for(record, capability) if record is not None else None
            if record is None or index is None:
                return CompleteOutcome.UNKNOWN, None
            # A cancel reached its run (its own, or its run tree's): every
            # call settles as cancelled, never as this output (G-285).
            settled_cancelled = _settle_if_cancelled(live, record, closed)
            if settled_cancelled is not None:
                return (
                    CompleteOutcome.ALREADY_DONE
                    if call_for(settled_cancelled, capability) is not None
                    else CompleteOutcome.UNKNOWN
                ), None
            calls = calls_of(record)
            call = calls[index]
            status = call.get("status")
            if status in ("done", "expired", "cancelled"):
                return CompleteOutcome.ALREADY_DONE, None
            if status != "pending":
                return CompleteOutcome.UNKNOWN, None
            if deadline_of(call) <= now:
                call["status"], call["output"] = "expired", EXPIRED_TEXT
                # It completed nothing: the host's.
                call["completed_by"] = _HOST_ACTOR
                outcome = CompleteOutcome.EXPIRED
                resumer[0] = None
            else:
                call["status"], call["output"] = "done", text
                call["completed_by"] = by
                outcome = CompleteOutcome.OK
            # Any other call found past its deadline here is the host's, and
            # a turn it settled last resumes as nobody.
            if _expire_overdue(record, now) > 0:
                resumer[0] = None
            return outcome, _settle_or_keep(live, record)

        events: list[PendingToolSettled] = []
        try:
            outcome, settled = _collecting_settled(
                lambda: session.lock(change, *self._locks(session, self._completion_wait(session))),
                events,
            )
        finally:
            self._announce_settled(session, events, closed)
        if settled is not None:
            self._resume(session, settled, resumer[0])
        return outcome

    def expire_pending_tools(self, session: Session, *, actor: str = "host") -> int:
        """Settle every pending call whose deadline has passed with the
        deadline error, and resume the turn once none is left. How many it
        settled. The calls it settles are attributed as :meth:`complete_tool`'s
        are: to ``actor`` (the host by default); an actor that is not a
        non-empty plain ``str`` is refused before anything is written."""
        by = _completing_actor(actor)
        now = self._pending_now()
        closed: list[str] = []

        def change(live: Session) -> tuple[int, dict[str, Any] | None]:
            record = live.pending_tool_record()
            if record is None:
                return 0, None
            # A cancel reached its run: nothing expires as such, every call
            # settles as cancelled (G-285).
            if _settle_if_cancelled(live, record, closed) is not None or not record.get("held"):
                return 0, None
            count = _expire_overdue(record, now, by)
            return count, _settle_or_keep(live, record)

        events: list[PendingToolSettled] = []
        try:
            count, settled = _collecting_settled(
                lambda: session.lock(change, *self._locks(session, self._completion_wait(session))),
                events,
            )
        finally:
            self._announce_settled(session, events, closed)
        if settled is not None:
            self._resume(session, settled, None if by == _HOST_ACTOR else by)
        return count

    def settle_cancelled_tools(self, session: Session, run_id: str) -> None:
        """Settle the held tools of a run WAITING on them (``awaiting_tool``)
        that a cancel reached (G-391.6 A, G-285), under the session lock:
        every pending call settles "Tool call was interrupted, it may have
        run", the held step is recorded, held tasks return to their worker,
        and the run ends ``cancelled``, announced with ``run.cancelled`` by
        whichever caller's write ended it, unless its own cancel already
        announced it. It never resumes; only the hashes
        stay, so a late completion reads ``already_done``. A run that is not
        waiting, or not cancelled, is left alone. While another request holds
        the session lock it raises ``session_locked`` having written nothing.

        Internal: called by :meth:`Session.cancel`."""
        closed: list[str] = []

        def change(live: Session) -> None:
            if live.run_status(run_id) != "awaiting_tool" or not live.cancel_requested_for(run_id):
                return
            record = live.pending_tool_record()
            if record is not None and record.get("run_id") == run_id:
                _settle_if_cancelled(live, record, closed)
            elif live.close_cancelled_awaiting(run_id) is True:
                closed.append(run_id)

        events: list[PendingToolSettled] = []
        try:
            _collecting_settled(
                lambda: session.lock(change, *self._locks(session, self._completion_wait(session))),
                events,
            )
        finally:
            self._announce_settled(session, events, closed)

    def cancel_held_tools(self, session: Session, run_id: str) -> bool:
        """Cancel the held tools of run ``run_id``, which had already ENDED
        (``failed`` or ``completed``, as stored) while its step was held
        (G-391.6 F3 ruling). Decided and done under the session lock,
        re-reading the state inside it: a completion or a new turn that
        landed first wins, and this returns False with nothing written and
        no event. Its HELD TOOLS are cancelled, not the run, which keeps its
        status: the calls are settled and, only once that returned, the
        ``held_cancelled`` mark is written to the session's own held-cancel
        key (bounded to the last 20 runs), all in the lock; then
        ``run.cancel_requested`` (``ended_holding``) and
        ``run.held_tools_cancelled``. Never ``run.cancelled``. A settle that
        raises leaves no mark and emits nothing. While another request holds
        the session lock it raises ``session_locked`` having written nothing.

        Internal: called by :meth:`Session.cancel`."""
        identity: dict[str, str | None] = {}

        def change(live: Session) -> list[str] | None:
            first = live.pending_tool_record()
            if first is None or first.get("run_id") != run_id or not first.get("held"):
                return None
            # Re-read INSIDE: whatever landed since the first read (a
            # completion, a new turn) is what this decides on.
            live._cached_state = None
            record = live.pending_tool_record()
            if record != first or record is None:
                return None
            # The status AS STORED, never the cancel reading of run().
            if live.run_status(run_id) not in ("failed", "completed"):
                return None
            if live.cancel_requested_for(run_id):
                return None
            parent_id, root_id = live._stored_run_tags(run_id)
            identity.update(parent=parent_id, root=root_id)
            still = _cancel_calls(live, record)
            # Only once the settle has returned: a settle that raised
            # leaves no mark, and no event is emitted.
            live.mark_held_cancelled(run_id)
            return still

        events: list[PendingToolSettled] = []
        still = _collecting_settled(
            lambda: session.lock(change, *self._locks(session, self._completion_wait(session))),
            events,
        )
        if still is None:
            return False
        parent_id, root_id = identity.get("parent"), identity.get("root")
        # Never run.cancelled: this run's end was already announced.
        self._emit(
            RunCancelRequested(
                run_id=run_id,
                session_key=session.key(),
                parent_run_id=parent_id,
                root_run_id=root_id,
                harness_agent=session.agent,
                state="ended_holding",
                at=_now(),
            )
        )
        try:
            # The settled calls, between the request and the close.
            for event in events:
                self._emit(event)
        finally:
            self._emit(
                HeldToolsCancelled(
                    session_key=session.key(),
                    run_id=run_id,
                    parent_run_id=parent_id,
                    root_run_id=root_id,
                    harness_agent=session.agent,
                    tool_call_ids=tuple(still),
                    at=_now(),
                )
            )
        return True

    def _announce_settled(
        self, session: Session, settled: Sequence[PendingToolSettled], closed: Sequence[str]
    ) -> None:
        """The settled calls first, then ``run.cancelled`` for each waiting
        run this caller's write ended, whatever a settled listener does."""
        try:
            for event in settled:
                self._emit(event)
        finally:
            self._announce_cancelled(session, closed)

    def _announce_cancelled(self, session: Session, closed: Sequence[str]) -> None:
        """``run.cancelled`` for each waiting run whose end this caller's
        write moved to ``cancelled`` (:meth:`Session.close_cancelled_awaiting`):
        exactly one caller ever does, for each run."""
        for run_id in closed:
            parent_id, root_id = session._stored_run_tags(run_id)
            self._emit(
                RunCancelled(
                    run_id=run_id,
                    session_key=session.key(),
                    parent_run_id=parent_id,
                    root_run_id=root_id,
                    harness_agent=session.agent,
                    at=_now(),
                )
            )

    def pending_tools(self, session: Session) -> list[dict[str, Any]]:
        """The calls this session's turn is waiting on. Never a capability
        and never its hash."""
        return session.pending_tools()

    def _completion_wait(self, session: Session) -> float:
        value = self._settings(session).get("lock_wait", 0)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    def _resume(
        self, session: Session, settled: Mapping[str, Any], actor: str | None = None
    ) -> None:
        """The turn continues as exactly an empty-prompt send, run as
        ``actor`` (whoever settled the last call; None: nobody), unless the
        held step asks a person, the run is a subagent child's (its parent
        decides), or the session's run is no longer that run awaiting tools."""
        facts = _resume_facts_of(settled.get("resume"), settled.get("tool_names"), session.agent)
        if settled.get("asks") or settled.get("child") or facts is None:
            return
        # The status AS STORED, never the cancel reading of run(); and a run
        # a cancel reached never resumes.
        run_id = settled.get("run_id")
        if (
            not isinstance(run_id, str)
            or session.run_status(run_id) != "awaiting_tool"
            or session.cancel_requested_for(run_id)
        ):
            return
        try:
            self._turn(session, "", resume=facts, run_actor=actor, resumes=run_id)
        except _ResumeMovedOn:
            # The run moved on before the resume held the lock: what is
            # there now is another turn's, and is left as it is.
            return
        except Exception as failure:  # noqa: BLE001 - reported; the result stays recorded
            logging.getLogger(__name__).warning(
                "A turn resumed after its pending tools settled failed: %s.", class_label(failure)
            )

    @staticmethod
    def _assert_document(schema: dict[str, Any], response: LlmResponse) -> None:
        """Refuse a document the caller cannot use, naming which of the two it is.

        Text holding no document at all and a document with the wrong shape are
        separate codes because the next move differs: the first is a prompting or
        budget problem, the second a schema one.
        """
        if response.structured is None:
            raise HarnessError.structured_unreadable(response.text)

        problems = schema_problems(schema, response.structured, schema_name(schema))

        if problems:
            raise HarnessError.structured_schema_violation(response.text, problems)

    def _finish(
        self,
        session: Session,
        run_id: str,
        called: list[str],
        finish_reason: str,
        text: str,
        run: RunContext,
        stopped_because: str | None,
        stopped_code: str | None = None,
    ) -> AgentResponse:
        ended_as, _ = session.end_run(
            run_id, "completed", {"finish_reason": finish_reason, "tool_calls": list(called)}
        )
        # A cancel that landed during the last step still ends the run
        # cancelled (G-285); its answer is kept in the thread. Raised, so the
        # turn's failure path announces run.cancelled, once.
        if ended_as == "cancelled":
            raise HarnessError.run_cancelled()
        # G-360: when the run is over, the plan reads the thread it left.
        self._plans.after_turn(session)
        # A root run that holds part of a run tree's budget settles it, and
        # a child its delegation's count.
        self._settle_child(session, run_id)
        self._trees.finished(session, run_id)
        self._emit(
            RunFinished(
                run_id=run_id,
                session_key=session.key(),
                finish_reason=finish_reason,
                tool_calls=tuple(called),
                steps=run.ledger.steps,
                cost_usd=None if run.ledger.unmetered_runs > 0 else run.ledger.cost_usd,
                at=_now(),
                harness_agent=session.agent,
            )
        )

        return AgentResponse(
            run_id=run_id,
            text=text,
            steps=run.ledger.steps,
            tool_calls=called,
            finish_reason=finish_reason,
            stopped_because=stopped_because,
            stopped_code=stopped_code,
        )

    def _settle_child(self, session: Session, run_id: str) -> None:
        """Replace a child run's claim on its delegation budget with the steps
        it took, children included (G-387). A failed write is reported; the
        hold is then charged in full once it expires."""
        member = self._trees.members.get(run_id)
        if member is None or not member.get("child_claim"):
            return
        member["child_claim"] = False
        took = member["ledger"].steps - int(member.get("begin_steps", member["ledger"].steps))
        try:
            session.settle_child_steps(run_id, took)
        except Exception as failure:  # noqa: BLE001 - the hold is charged in full once it expires
            logging.getLogger(__name__).warning(
                "A child step count update failed: %s.", class_label(failure)
            )

    def _emit(self, event: HarnessEvent) -> None:
        if self._events is not None:
            self._events.emit(event)


#: What :meth:`AgentRuntime._unresolved` finds: the open calls, the results
#: the step has, the decisions, each open call's approval id, the tool scope,
#: the ambiguous call ids, whether the step repeats an id, and each open
#: call's index in its step.
_Unresolved = tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[str | None],
    tuple[list[str], bool] | None,
    set[str],
    bool,
    list[int],
]


def _still_waiting(live: Session, run_id: str) -> bool:
    """Under the session lock: the session's run, as stored, is still
    ``run_id`` waiting on its tools, no cancel reached it, and no held step
    has been recorded since (the settle removed the record)."""
    return (
        live.run_status(run_id) == "awaiting_tool"
        and not live.cancel_requested_for(run_id)
        and live.pending_tool_record() is None
        and _ends_with_run(*live.thread().snapshot(), run_id)
    )


def _ends_with_run(
    stored: Sequence[Mapping[str, Any]], entries: Sequence[ThreadMessage], run_id: str
) -> bool:
    """Whether the thread still ends with run ``run_id``'s own rows: its last
    row and its last tool step were both written by the harness for that run.
    Only the store's record of who wrote a row counts, never what a row says
    of itself, so a row a host recorded after the step never passes."""
    if not entries:
        return False
    last = entries[-1]
    step = last_tool_step(stored)
    return (
        last.written_by_harness
        and last.run_id == run_id
        and step is not None
        and entries[step].written_by_harness
        and entries[step].run_id == run_id
    )


def _resume_facts_of(value: object, tool_names: object, actor: str | None) -> dict[str, Any] | None:
    """The stored resume facts (R1), read strictly: ``agent`` (this
    session's named agent, or None), ``steps_left`` (at least one),
    ``cost_left`` (None or more than zero), the record's ``tool_names`` as
    the offer, and this port's optional ``steps_used`` / ``agent_spend``.
    Anything else, or nothing left: no automatic resume. ``actor`` (who the
    held turn ran as) may be there and is never read: the resumed turn runs
    as whoever settled its last call."""
    known = {"agent", "actor", "steps_left", "cost_left", "steps_used", "agent_spend"}
    if (
        not isinstance(value, Mapping)
        or not {"agent", "steps_left", "cost_left"} <= set(value)
        or not set(value) <= known
    ):
        return None
    left, cost, who = value["steps_left"], value["cost_left"], value["agent"]
    used, spend = value.get("steps_used", 0), value.get("agent_spend")
    if (
        not isinstance(tool_names, list)
        or not all(isinstance(name, str) for name in tool_names)
        or isinstance(left, bool)
        or not isinstance(left, int)
        or left < 1
        or (
            cost is not None
            and (
                isinstance(cost, bool)
                or not isinstance(cost, (int, float))
                or not math.isfinite(cost)
                or cost <= 0
            )
        )
        or (who is not None and not isinstance(who, str))
        or who != actor
        or isinstance(used, bool)
        or not isinstance(used, int)
        or used < 0
        or (spend is not None and not isinstance(spend, Mapping))
    ):
        return None
    return {
        "offer": list(tool_names),
        "steps_left": left,
        "cost_left": None if cost is None else float(cost),
        "steps_used": used,
        "agent_spend": spend,
    }


def _minted() -> tuple[str, list[str], str]:
    """A fresh call nonce, the capability in a clearable list, and its hash."""
    nonce, capability, hashed = mint()
    return nonce, [capability], hashed


def _stripped_stop(stop: BaseException) -> BaseException:
    """``stop``'s class, with nothing ``start`` could have put in it: no
    message, no traceback, no cause or context (F2). A ``SystemExit`` keeps a
    numeric exit code, so the process exits as the host asked."""
    bare: BaseException
    if isinstance(stop, SystemExit) and (stop.code is None or isinstance(stop.code, int)):
        bare = SystemExit(stop.code)
    else:
        try:
            bare = type(stop)()
        except Exception:  # noqa: BLE001 - a class that needs arguments
            bare = stop
            bare.args = ()
    bare.__traceback__ = None
    bare.__cause__ = None
    bare.__context__ = None
    bare.__suppress_context__ = True
    return bare


_R = TypeVar("_R")

#: Who the turn running in this context runs as (None: nobody). Set by every
#: turn for itself; kept in a held step's resume record, never read back.
_RUN_ACTOR: ContextVar[str | None] = ContextVar("_RUN_ACTOR", default=None)

#: The ``run.pending_tool_settled`` events of the held steps recorded in
#: this context, collected under the session lock and announced by the entry
#: point once it has made every durable decision, in the reference's order.
_SETTLED: ContextVar[list[PendingToolSettled] | None] = ContextVar("_SETTLED", default=None)

#: Who completed a call when the completing call names no actor.
_HOST_ACTOR = "host"


def _collecting_settled(work: Callable[[], _R], settled: list[PendingToolSettled]) -> _R:
    """Run ``work`` with ``settled`` collecting the held calls it settles."""
    token = _SETTLED.set(settled)
    try:
        return work()
    finally:
        _SETTLED.reset(token)


def _settled_events(live: Session, record: Mapping[str, Any]) -> list[PendingToolSettled]:
    """One ``run.pending_tool_settled`` per call of ``record`` that settled
    (``done``, ``expired`` or ``cancelled``), tagged with the run as stored."""
    run_id = str(record.get("run_id"))
    parent_id, root_id = live._stored_run_tags(run_id)
    at = _now()
    out: list[PendingToolSettled] = []
    for call in calls_of(dict(record)):
        status = call.get("status")
        if status not in ("done", "expired", "cancelled"):
            continue
        call_id, name, by = (
            call.get("tool_call_id"),
            call.get("tool_name"),
            call.get("completed_by"),
        )
        out.append(
            PendingToolSettled(
                session_key=live.key(),
                run_id=run_id,
                parent_run_id=parent_id,
                root_run_id=root_id,
                harness_agent=live.agent,
                tool_call_id=call_id if isinstance(call_id, str) else None,
                tool_name=name if isinstance(name, str) else "",
                status=str(status),
                # The stamp written when the call settled; the host's for
                # anything else.
                completed_by=str.__str__(by) if type(by) is str and by else _HOST_ACTOR,
                at=at,
            )
        )
    return out


def _expire_overdue(record: dict[str, Any], now: int, expirer: str = _HOST_ACTOR) -> int:
    """Settle every pending call of ``record`` past its deadline as expired,
    attributed to ``expirer``: the actor an explicit expiry names, the host
    for expiry anything else finds."""
    count = 0
    for call in calls_of(record):
        if call.get("status") == "pending" and deadline_of(call) <= now:
            call["status"], call["output"] = "expired", EXPIRED_TEXT
            call["completed_by"] = expirer
            count += 1
    return count


def _completing_actor(actor: object) -> str:
    """The actor a completing call names (:func:`_plain_actor`)."""
    return _plain_actor(actor, "completion actor")


def _plain_actor(actor: object, kind: str) -> str:
    """An actor the host names, as a plain ``str`` copy: a non-empty exact
    ``str``. A ``str`` subclass (its reads may differ from what would be
    stored) is refused ``inconsistent_host_value``; anything else is refused
    as an invalid argument. Names no value."""
    if type(actor) is not str:
        if isinstance(actor, str):
            raise HarnessError.inconsistent_host_value(kind)
        raise TypeError(f"A {kind} must be a non-empty string.")
    if actor == "":
        raise ValueError(f"A {kind} must be a non-empty string.")
    return str.__str__(actor)


def _settle_or_keep(live: Session, record: dict[str, Any]) -> dict[str, Any] | None:
    """Under the session lock: record the held step when no call is pending
    any more (returning the record), else save the record (None)."""
    if not record.get("held") or any(
        call.get("status") in ("pending", "starting") for call in calls_of(record)
    ):
        live.put_pending_tool_record(record)
        return None
    _record_held(live, record)
    return record


def _record_held(live: Session, record: Mapping[str, Any]) -> None:
    """Write the held step's results, each marked one replaced by its call's
    output, attributed to the run that went pending; return its tasks to
    their worker; remove the record. A result whose call has an outcome
    already (a row a host wrote meanwhile) is not written again."""
    outputs = {
        call.get("id"): call.get("output")
        for call in calls_of(record)
        if isinstance(call.get("id"), str)
    }
    run_id = str(record.get("run_id"))
    position = record.get("step_position")
    indexes = record.get("call_indexes")
    rows = record.get("held")
    held = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    entries: list[dict[str, Any]] = []
    for result in held.get("tool_results", []) if isinstance(held, dict) else []:
        if not isinstance(result, dict):
            continue
        value = result.get("result")
        if isinstance(value, str) and value.startswith(MARKER):
            output = outputs.get(value[len(MARKER) :])
            result = {**result, "result": output if isinstance(output, str) else EXPIRED_TEXT}
        entries.append(result)
    by_index = (
        list(zip(indexes, entries, strict=False))
        if isinstance(indexes, list) and len(indexes) == len(entries)
        else list(enumerate(entries))
    )

    def rows_for(stored: list[dict[str, Any]], positions: list[int]) -> list[dict[str, Any]] | None:
        if not isinstance(position, int):
            return None
        at = _at_position(stored, positions, position)
        if at is None:
            return None
        done = set(call_results(step_calls(stored[at]), owned_rows(stored, at)))
        keep = [entry for index, entry in by_index if index not in done]
        return [answering_step(tool_result_row(keep), position)] if keep else None

    _record_in_run(live.thread(), [], run_id, rows_for)
    live.tasks().release_held(run_id)
    live.put_pending_tool_record(None)
    # Its calls are announced settled by the entry point, once it has made
    # every durable decision (the run's end included).
    collector = _SETTLED.get()
    if collector is not None:
        collector.extend(_settled_events(live, record))


def _forget_pending(session: Session, nonce: str, ttl: float, wait: float) -> None:
    """Drop the entry of a call whose start raised."""

    def change(live: Session) -> None:
        record = live.pending_tool_record()
        if record is None:
            return
        record["calls"] = [call for call in calls_of(record) if call.get("id") != nonce]
        live.put_pending_tool_record(
            None if not record["calls"] and not record.get("held") else record
        )

    session.lock(change, ttl, wait)


def _settle_at_entry(
    session: Session,
    now: int,
    ttl: float,
    wait: float,
    announce: Callable[[Session, Sequence[str]], None] | None = None,
    emit: Callable[[HarnessEvent], None] | None = None,
) -> None:
    """Before a new message, a resume or a decision (G-391.6 A), under the
    session lock: a run a cancel reached has its calls settled as cancelled
    and, if it was waiting, its end written (``announce`` is handed the run
    whose end this wrote); a record whose run never held its step is dropped;
    calls past their deadline expire; any still pending refuses the request
    (``awaiting_tool``); once none is, the held step is recorded WITHOUT a
    resume, and the request proceeds."""
    if session.pending_tool_record() is None:
        return
    closed: list[str] = []

    def change(live: Session) -> None:
        record = live.pending_tool_record()
        if record is None:
            return
        if _settle_if_cancelled(live, record, closed) is not None:
            # Settled as cancelled: the request proceeds, and the record of
            # hashes goes with it.
            live.put_pending_tool_record(None)
            return
        if not record.get("held"):
            live.put_pending_tool_record(None)
            return
        _expire_overdue(record, now)
        if any(call.get("status") == "pending" for call in calls_of(record)):
            live.put_pending_tool_record(record)
            raise HarnessError.awaiting_tool()
        _record_held(live, record)

    settled: list[PendingToolSettled] = []
    try:
        _collecting_settled(lambda: session.lock(change, ttl, wait), settled)
    finally:
        source = session._offer_source
        runtime = source if isinstance(source, AgentRuntime) else None
        try:
            if emit is None and runtime is not None:
                emit = runtime._emit
            if emit is not None:
                for event in settled:
                    emit(event)
        finally:
            if closed:
                if announce is None and runtime is not None:
                    announce = runtime._announce_cancelled
                if announce is not None:
                    announce(session, closed)


def _cancel_calls(live: Session, record: Mapping[str, Any]) -> list[str]:
    """Under the session lock: settle every call of ``record`` still pending
    (or starting) as cancelled, "Tool call was interrupted, it may have run"
    (each started, so each may have run), record the held step, return its
    tasks to their worker, and keep only the hashes, so a late completion
    reads ``already_done``. The provider ids of the calls it cancelled."""
    calls = [dict(call) for call in calls_of(dict(record))]
    still: list[str] = []
    for call in calls:
        if call.get("status") in ("pending", "starting"):
            call["status"], call["output"] = "cancelled", CANCELLED_TEXT
            call["completed_by"] = _HOST_ACTOR
            if isinstance(call.get("tool_call_id"), str):
                still.append(call["tool_call_id"])
    _record_held(live, {**record, "calls": calls})
    live.put_pending_tool_record(
        {
            "run_id": record.get("run_id"),
            "held": [],
            "cancelled": True,
            "calls": [
                {"id": call.get("id"), "hash": call.get("hash"), "status": "cancelled"}
                for call in calls
            ],
        }
    )
    return still


def _settle_if_cancelled(
    live: Session, record: dict[str, Any], closed: list[str]
) -> dict[str, Any] | None:
    """Under the session lock: when a cancel reached the run ``record``
    holds a step for (its own flag, or its run tree's), or settled its calls
    already, nothing of it settles as a success. Its calls settle as
    cancelled and, if it waits on them, its end is written ``cancelled``
    (``closed`` gets its id when this caller's write ended it). Returns the
    record as kept, or None when no cancel reached the run."""
    run_id = record.get("run_id")
    if not isinstance(run_id, str):
        return None
    settled = record.get("cancelled") is True and not record.get("held")
    if not settled and not live.cancel_requested_for(run_id):
        return None
    holding = bool(record.get("held"))

    def settle() -> None:
        if holding:
            _cancel_calls(live, record)

    # A waiting run: its calls are settled and its end written in one
    # cancel-lock section (refused whole, or done whole).
    ended = live.close_cancelled_awaiting(run_id, settle)
    if ended:
        closed.append(run_id)
    elif ended is None:
        # Not a waiting run (it ended while holding, or still runs): its
        # calls settle as cancelled, and no end is written here.
        settle()
    return live.pending_tool_record() or record


def _cancel_held_of(live: Session, run_id: str) -> None:
    """Settle the held calls of run ``run_id`` as cancelled (a cancel that
    reached it while its step ran)."""
    record = live.pending_tool_record()
    if record is not None and record.get("run_id") == run_id and record.get("held"):
        _cancel_calls(live, record)


def _stopped(run: RunContext) -> bool:
    """Whether the run may not start anything more: a host's own stop, or a
    person's durable cancel, read now from every process (G-285)."""
    return run.ledger.cancel_requested() or run.ledger.cancelled


def _dicts_of(value: object) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _step_position(thread: Thread, rows: Sequence[Mapping[str, Any]]) -> int:
    """The thread POSITION of the last step with tool calls in ``rows`` (as
    :meth:`Thread.rows` read them), or 0."""
    at = last_tool_step(rows)
    if at is None:
        return 0
    entries = thread.messages()
    return entries[at].position if at < len(entries) else 0


def _at_position(
    rows: Sequence[Mapping[str, Any]], positions: Sequence[int], position: int
) -> int | None:
    """The index in ``rows`` of the step at thread ``position`` (``positions``
    the rows' stored positions, index for index), or None."""
    for index, stored in enumerate(positions):
        if stored == position and index < len(rows):
            return index if step_calls(rows[index]) else None
    return None


#: The one outcome of an open call of a resumed step whose tool the mode
#: lists but nothing supplies (G-387 round 18, G-472 E2; the reference's
#: text): it could never have run, and it never will.
NOT_OFFERED_RESULT = "Tool call was not run because its tool is not offered"

#: The one outcome of an approved call on a step parked with no offer record
#: the harness can verify, closed by a denial of another of its calls.
UNVERIFIABLE_RESULT = (
    "Tool call was not run because its step has no offer record the harness can verify"
)


def _only_deniable(rows: list[dict[str, Any]]) -> bool:
    """Whether the paused step in ``rows`` can only be denied: it has no
    record the harness can verify of what was offered when it parked (no
    record on a host row or a row with no recorded names, a record that
    cannot be read, or one that contradicts the row's recorded names)."""
    scope = approval_tool_scope(rows)
    if scope is None:
        return False
    parked = unsupplied_at_park(rows)
    return (
        parked == EVERY_CALL_UNSUPPLIED
        or (parked is None and scope[1])
        or (not scope[1] and park_record_contradicts(rows, scope[0]))
    )


def _judged_step(rows: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any] | None]:
    """The paused step in ``rows`` a resume judges: its place and its row."""
    at = requested_step(rows)
    return at, (rows[at] if at is not None else None)


def _denies(work: _Unresolved | None) -> bool:
    """Whether a decision recorded for one of the step's open calls is a
    denial: what lets a step that can only be denied be closed."""
    if work is None:
        return False
    decisions, approval_ids = work[2], work[3]
    return any(
        approval is not None
        and isinstance(decisions.get(approval), Mapping)
        and decisions[approval].get("approved") is False
        for approval in approval_ids
    )


def _plain_response(response: LlmResponse) -> LlmResponse:
    """``response`` with each tool call copied once to plain data, as a store
    keeps it: arguments no store can hold are the unusable marker (the call
    asks nobody and runs nothing)."""
    if not response.tool_calls:
        return response
    calls: list[LlmToolCall] = []
    for call in response.tool_calls:
        try:
            arguments = stored_form(call.arguments)
        except (TypeError, ValueError, RecursionError):
            arguments = UNUSABLE_ARGUMENTS_RECORD
        else:
            if not agrees(call.arguments, arguments):
                raise HarnessError.inconsistent_host_value(TOOL_CALL)
        summary = entry_form(call.reasoning_summary)
        if not agrees(call.reasoning_summary, summary):
            raise HarnessError.inconsistent_host_value(TOOL_CALL)
        calls.append(
            replace(
                call,
                id=_plain_text(call.id),
                name=_plain_text(call.name),
                arguments=arguments,
                result_id=_plain_text(call.result_id),
                reasoning_id=_plain_text(call.reasoning_id),
                reasoning_summary=summary,
            )
        )
    return replace(response, tool_calls=calls)


def _sealed_step(response: LlmResponse, calls: Sequence[ToolCallInput]) -> dict[str, Any]:
    """The model's step as it is stored, sealed once: unusable arguments
    STORED as the marker, flagged (thr-0055; core's record), so the model's
    text is never kept and the record never reads back as a call that can
    run; and every row's tool-call items as what ran (:func:`as_ran`)."""
    row = assistant_row(response.text, calls, response.additional_content)
    row["tool_calls"] = [
        as_stored_call(stored) if usable_arguments(call.arguments) is None else stored
        for stored, call in zip(row["tool_calls"], response.tool_calls, strict=True)
    ]
    return as_ran(row)


def _plain_text(value: Any) -> Any:
    """A model client's identifier: None as given, else exactly a ``str``
    (anything else, a ``str`` subclass included, refused
    ``inconsistent_host_value``)."""
    if value is None:
        return None
    return exact_text(value, TOOL_CALL)


#: A tool's result that JSON cannot hold: the call fails, nothing of it kept.
UNSERIALISABLE_RESULT = "The tool's result could not be serialised, so it was not recorded."


def _result_text(result: Any) -> str:
    """A tool's result as it is recorded: its stored form, a string as it
    is and anything else as its JSON text. A result JSON cannot hold, or
    whose own reads disagree with its stored form, raises
    :class:`_ResultRefused`, and the call's outcome is exactly that refusal;
    the value is never kept."""
    try:
        stored = stored_form(result)
    except (TypeError, ValueError, RecursionError):
        raise _ResultRefused(UNSERIALISABLE_RESULT) from None
    if not agrees(result, stored):
        raise _ResultRefused(str(HarnessError.inconsistent_host_value(TOOL_RESULT)))
    return stored if isinstance(stored, str) else json.dumps(stored)


class _ResultRefused(Exception):
    """A tool's result that is not recorded: ``text`` is its outcome."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.text = text


#: Whether a paused call (its tool's name, its id, its approval id) is NOT
#: OFFERED: its tool unsupplied when its step parked, or now (G-472 E2, G-493).
Unsupplied = Callable[[str, "str | None", "str | None"], bool]


def _never_started(
    rows: Sequence[Mapping[str, Any]],
    at: int,
    answering: Collection[int],
    unsupplied: Unsupplied | None,
) -> list[dict[str, Any]]:
    """The one outcome of each call of the step at ``at`` that no request
    asks about (it needed nobody) and that has neither a started row nor an
    outcome, nor one being written now (``answering``), recorded with the
    resolution (G-387 round 17): :data:`INTERRUPTED_RESULT`, on any step.

    The ABSENCE of a started row never proves a call did not run (G-387
    round 18, A21): the published 0.5.x line wrote none for an ungated call,
    so a call it was running when its worker died has none either, and a
    host's step may have been run by the host. "Not run" is said only by the
    write that knows it (:meth:`AgentRuntime._not_started`, when the started
    write failed), never inferred here; a false "not run" would stand as the
    call's one outcome and invite the model to run a side effect again.

    The one exception (G-387 round 18, G-472 E2): a call to a tool the mode
    lists but nothing supplies to the session (or the authorizer refuses)
    could never have run, so it is answered :data:`NOT_OFFERED_RESULT`.
    """
    calls = step_calls(rows[at])
    requested = {call for _, call in step_requests(rows, at) if call is not None}
    done = set(call_results(calls, owned_rows(rows, at))) | set(started_calls(rows, at))
    return [
        tool_result_entry(
            ToolCallInput(
                id=str(call.get("id") or ""),
                name=str(call.get("name") or ""),
                arguments=usable_arguments(call.get("arguments")) or {},
                result_id=call.get("result_id") if isinstance(call.get("result_id"), str) else None,
            ),
            NOT_OFFERED_RESULT
            if unsupplied is not None
            and unsupplied(
                str(call.get("name") or ""),
                call.get("id") if isinstance(call.get("id"), str) else None,
                None,
            )
            else INTERRUPTED_RESULT,
        )
        for index, call in enumerate(calls)
        if index not in requested and index not in done and index not in answering
    ]


def _awaiting(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the session waits on a person's approval a resume would act
    on: one still undecided, or one decided whose call has no result yet
    (G-387 round 10). Either refuses a runner start while it is answerable,
    so a delegation never voids a decision a person recorded."""
    return bool(pending_approval_ids(rows)) or bool(decided_unresolved_ids(rows))


def _text_of(error: BaseException) -> str:
    """A failed tool's message, as its result for the model. A message that
    cannot be read names the class only, so the failure stays a result."""
    try:
        return str(error)
    except Exception:  # noqa: BLE001 - an unreadable message names its class
        return class_label(error)


def _quietly(step: Callable[[], object]) -> None:
    """One cleanup step of a failed run, whose own failure never skips the
    next: reported by class only."""
    try:
        step()
    except Exception as failure:  # noqa: BLE001 - cleanup reports, never raises
        logging.getLogger(__name__).warning(
            "A failed run's cleanup step failed: %s.", class_label(failure)
        )


def _end_failed(
    session: Session, run_id: str, run: RunContext, error: BaseException, failure: str
) -> tuple[str, bool] | None:
    """End a run that raised (G-285): ``cancelled`` when a cancel stopped it
    (or its flag was set before it ended), ``failed`` otherwise. The status
    written and whether this process announces ``run.cancelled``; None when
    the write itself failed.

    The error's code alone never ends a run cancelled: host code can raise a
    ``run_cancelled`` error of its own. Only a cancel this run's tree read
    (its ledger) or its durable flag does."""
    try:
        if harness_code(error) == "run_cancelled" and run.ledger.cancel_requested():
            return "cancelled", session.cancel_run(run_id)
        return session.end_run(run_id, "failed", {"failure": failure})
    except Exception as problem:  # noqa: BLE001 - the run's failure is what propagates
        logging.getLogger(__name__).warning(
            "A failed run's cleanup step failed: %s.", class_label(problem)
        )
        return None


def _nothing() -> None:
    """The leave of a turn that is not a runner start: it entered no view."""


def _failure(error: BaseException) -> str:
    """What a failed run records (G-385, G-387): a structured failure's code,
    or the class, harness code and a fixed description. Every attribute read
    guarded: a missing or raising one names the class only."""
    code = harness_code(error)
    try:
        document = getattr(error, "document", None) if isinstance(error, HarnessError) else None
    except Exception:  # noqa: BLE001 - a getter that raises holds no document
        document = None
    if document is not None and code:
        return code
    try:
        return failure_of(error)
    except Exception:  # noqa: BLE001 - never fails the cleanup it is part of
        return f"{class_label(error)}: the run failed."


def _allowance(facts: Mapping[str, Any], forged: bool) -> dict[str, Any]:
    """The run's allowance from its facts (G-387); a forged steps-used count
    fails closed."""
    found = allowance(facts)
    if "invalid" in found:
        # Every kind the runtime hands over is known and carries what it
        # needs; an invalid answer is a bug, and a run never starts on one.
        raise HarnessError.run_not_permitted("This run's step allowance could not be decided.")
    result: dict[str, Any] = (fail_closed(found) if forged else found)["allowance"]
    return result


def _time_spent_closed(run: RunContext) -> bool:
    """Whether a context's time is spent, for the start gate: a limit that is
    not a finite number (NaN compares false with everything) is spent, never
    read as no limit."""
    limit: Any = run.budget.max_seconds
    if limit is None:
        return False
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
        return True
    return run.ledger.elapsed_seconds() >= limit


def _cost_fact(contexts: Sequence[RunContext], run: RunContext) -> str:
    """The start gate's cost fact: ``spent`` when any cost limit that would
    stop the child is spent (a context's cost cap, or the child agent's spend
    ceiling), ``unenforceable`` when one cannot be metered, else ``ok``. A cap
    that is not a finite number is spent."""
    spent = unenforceable = False
    for each in contexts:
        cap: Any = each.budget.max_cost_usd
        if cap is None:
            continue
        unusable = (
            isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap)
        )
        if unusable or each.ledger.cost_usd >= cap:
            spent = True
        elif each.ledger.unmetered_runs > 0:
            unenforceable = True
    stop = run.agent_stop()
    if stop is not None:
        if stop.code == "agent_spend_ceiling_exceeded":
            spent = True
        else:
            unenforceable = True
    return "spent" if spent else "unenforceable" if unenforceable else "ok"


def _decidable(session: Session, rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a decision on the session's pending approval would be accepted
    (the answerability rule, :func:`assert_decidable`). Only the rule's own
    answers make it unanswerable: a read that raises is not an answer, and
    propagates, so the start it decides fails closed (G-387)."""
    return _unanswerable(session, rows) is None


def _time_spent(run: RunContext) -> bool:
    """Whether the run's context has a time limit and it is spent. A limit
    that is not a finite number is spent (G-387)."""
    return _time_spent_closed(run)


def _structured(response: AgentResponse, document: Any) -> StructuredAgentResponse:
    return StructuredAgentResponse(
        run_id=response.run_id,
        text=response.text,
        steps=response.steps,
        tool_calls=response.tool_calls,
        finish_reason=response.finish_reason,
        pending_approvals=response.pending_approvals,
        stopped_because=response.stopped_because,
        stopped_code=response.stopped_code,
        awaiting_tool=response.awaiting_tool,
        decided_awaiting_resume=response.decided_awaiting_resume,
        structured=document,
    )


def _approval_expired(tool: str) -> str:
    return (
        f"Not run: the approval for {tool} was recorded by an earlier version and has expired. "
        "Call the tool again if it is still needed, and the person will be asked to approve it again."
    )


def _offered(offered: Sequence[HarnessTool], name: str) -> HarnessTool | None:
    return next((tool for tool in offered if tool.name == name), None)


def record_approval(
    session: Session, approval_id: str, approved: bool, reason: str | None = None
) -> None:
    """Answer a pending approval, durably.

    ``approved`` must be a ``bool`` and ``reason`` a string or None: each is
    copied once to plain data here, and every check and the write use only
    that copy (any other value raises ``TypeError``, with nothing written).

    The decision is RECORDED IN THE THREAD, not held anywhere else. Who may
    approve is the APPLICATION's decision, not this package's: the session is
    already scoped to a participant, so nobody can answer another participant's
    approval through it, but "this user may approve THIS action" is a question
    only the host can answer. Authorize before calling.

    Nothing runs until the next resume, ``send(session, "")``, which acts on
    every decision recorded by then and refuses any pending call still without
    one. With several pending, record them all first. A new message instead,
    or any row that supersedes the paused step (a later step with tool calls,
    or an assistant or user row recorded outside the runs that own the
    step), denies
    its open calls, "Tool call was not run because a later step replaced it", whatever was
    decided.

    ``approval_id`` is :attr:`PendingApproval.id`, not the tool call id.

    It must name an approval the session is waiting on (G-354). An id the run
    never issued, or one already answered, raises ``approval_not_pending``
    before anything is written.
    """
    if type(approved) is not bool:
        raise TypeError("approved must be a bool")
    if reason is not None and not isinstance(reason, str):
        raise TypeError("reason must be a string or None")
    _record_decision(
        session,
        exact_text(approval_id, DECISION),
        approved,
        None if reason is None else checked_form(reason, DECISION),
        _RESOLUTION_LOCK_SECONDS,
        _RESOLUTION_WAIT_SECONDS,
    )


def _record_decision(
    session: Session,
    approval_id: str,
    approved: bool,
    reason: str | None,
    ttl_seconds: float,
    wait_seconds: float,
    now: int | None = None,
) -> None:
    """The pending check and the write, together under the session lock.

    Apart, two decisions for one id (a double click, two reviewers, a retry
    racing the original) would both pass the check and both be written. The
    second now waits, finds the id answered, and is refused.
    """

    def write(live: Session) -> None:
        rows = live.thread().rows()
        # ANY DENY IS FINAL (G-401, decided by the owner: denial wins): a deny for an
        # approval already approved but not yet acted on is recorded and
        # revokes it; anything else for an answered id is refused.
        revoking = (
            not approved
            and approval_id in decided_unresolved_ids(rows)
            and first_decisions(rows).get(approval_id, {}).get("approved") is True
        )
        if approval_id not in pending_approval_ids(rows) and not revoking:
            raise HarnessError.approval_not_pending(approval_id)
        # Settled-cancelled, never pending: a cancelled run never resumes, and
        # its approvals are never decided (G-285).
        if live.approval_run_cancelled(approval_id):
            raise HarnessError.approval_cancelled(approval_id)
        # A decision the resuming turn could not act on at all is refused
        # here, with nothing written (G-387): a linked child with no saved
        # binding, or one too deep to run.
        assert_decidable(live, rows)
        # No budget refuses a decision (G-387): acting on an approved call
        # makes no provider call, so a resume with no steps or cost left acts
        # on it and takes no model step. Only what the call itself cannot
        # pass (its binding, depth, a call-level limit) is refused, when the
        # resume runs it.

        run = live.run()
        # A step whose call ids repeat cannot say which call a decision
        # answers: every decision on it is recorded as a DENIAL with the
        # G-392 text (G-387 round 13), as the PHP reference records it, so no
        # reader (a plan, a later resume) ever reads one as approved.
        tail = paused_approval_row(rows)
        repeated = tail is not None and repeats_call_ids(tail)

        # Fenced by the lock's lease (the PHP review's decision shape): a
        # holder whose lease lapsed after its pending check writes nothing.
        live.thread()._record_fenced(
            [
                tool_result_row(
                    [],
                    [
                        {
                            "approval_id": approval_id,
                            "approved": False if repeated else approved,
                            "reason": REPEATED_CALL_ID if repeated else reason,
                        }
                    ],
                )
            ],
            run["id"] if run else None,
        )

    # From inside a call the resolver is running on this very session (a
    # tool recording a decision on its own session): the lock is the one the
    # resolver holds, so wait only as long as the agent is CONFIGURED to, and
    # refuse with a fixed text that names no key (G-387 round 16).
    own = (_RESOLVING.get() or {}).get(session.key())
    if own is not None:
        ttl_seconds, wait_seconds = own
    # No decision while the turn waits on a tool that outlasts it (G-391.6 A).
    _settle_at_entry(session, int(time.time()) if now is None else now, ttl_seconds, wait_seconds)
    # A decision is never a runner start's own run: it reads the child's
    # records by the provisional rule, even from inside one (G-387 round 11).
    with outside_any_start():
        try:
            session.lock(write, ttl_seconds, wait_seconds)
        except HarnessError as error:
            if own is None or error.code != "session_locked":
                raise
            raise HarnessError(error.code, _OWN_SESSION_LOCKED) from None


def assert_decidable(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """The checks a resume with no context runs before it acts on anything,
    asked before a decision is recorded (G-387).

    :raises HarnessError: ``child_binding_missing`` or ``run_not_permitted``.
    """
    found = _unanswerable(session, rows)
    if found == "child_binding_missing":
        raise HarnessError.child_binding_missing()
    if found == "too_deep":
        raise HarnessError.run_not_permitted(
            "This decision cannot be acted on: its run is nested at or past the depth ceiling."
        )


def _unanswerable(session: Session, rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Why a decision on the session's pending approval would be refused
    (``child_binding_missing`` or ``too_deep``), or None when it would be
    accepted. A read that raises propagates: it is never an answer."""
    saved = ChildBinding.from_row(session.child_binding())
    if saved is None and not session.child_provisional():
        tail = paused_approval_row(rows)
        saved = ChildBinding.from_row(tail.get("harness_binding")) if tail else None
    route = binding_route("none", False, saved is not None, session.child_refs() is not None)
    if route["binding"] == "refused":
        return "child_binding_missing"
    if session.child_depth() >= MAX_DEPTH:
        return "too_deep"
    return None


def _digestible(arguments: Mapping[str, Any] | None) -> bool:
    """Whether a call's arguments can be digested for its decision events."""
    if arguments is None:
        return False
    try:
        args_digest(dict(arguments))
    except (TypeError, ValueError, RecursionError, UnicodeError):
        return False
    return True


def _call_input(call: LlmToolCall) -> ToolCallInput:
    return ToolCallInput(
        id=call.id,
        name=call.name,
        arguments=usable_arguments(call.arguments) or {},
        result_id=call.result_id,
        reasoning_id=call.reasoning_id,
        reasoning_summary=call.reasoning_summary,
    )


def _validate_runtime_config(config: Mapping[str, object]) -> None:
    for key in ("provider", "model"):
        value = config.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("Agent provider/model defaults must be nonempty strings or null.")
    ceiling = config.get("spend_ceiling")
    if ceiling is not None and (
        isinstance(ceiling, bool)
        or not isinstance(ceiling, (int, float))
        or not math.isfinite(ceiling)
        or ceiling <= 0
    ):
        raise ValueError("Agent spend_ceiling must be a positive finite number of USD or null.")
    for key in ("max_steps_ceiling", "max_output_tokens_per_call"):
        value = config.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError("Agent step/output ceilings must be positive integers or null.")
    for key in ("step_retries", "fallback_backoff_ms"):
        if key in config:
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Agent {key} must be a whole number of zero or more.")
    pricing = config.get("pricing")
    if pricing is not None and not isinstance(pricing, Mapping):
        raise ValueError("Agent pricing must be a map of provider to model to price.")
    urls = config.get("provider_urls")
    if urls is not None and (
        not isinstance(urls, Mapping)
        or not all(isinstance(key, str) and isinstance(url, str) for key, url in urls.items())
    ):
        raise ValueError("Agent provider_urls must be a map of provider name to base URL.")
    for key in ("lock_ttl", "lock_wait"):
        if key in config:
            value = config[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < (1 if key == "lock_ttl" else 0)
            ):
                raise ValueError(
                    "Agent lock settings must be whole seconds with positive TTL and nonnegative wait."
                )


def _first(values: Sequence[str | None]) -> str:
    """The first configured value; empty strings are refused at config time."""
    for value in values:
        if value:
            return value
    return "unknown"


def _narrowed_tools(ceiling: Sequence[str], requested: Sequence[str] | None) -> Sequence[str]:
    if requested is None or "*" in requested:
        return ceiling
    if "*" in ceiling:
        return requested
    for name in requested:
        if name not in ceiling:
            raise HarnessError.tool_not_available(name, ceiling)
    return requested


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
