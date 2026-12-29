"""The loop: prompt in, turns out, everything recorded."""

from __future__ import annotations

import json
import logging
import math
import uuid
from collections.abc import Callable, Container, Generator, Mapping, Sequence
from contextlib import nullcontext, suppress
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any, TypedDict

from prism_harness.address import validate_agent
from prism_harness.asked_subagents import ASKED_SUBAGENTS, asked_subagents, was_asked_about
from prism_harness.attachments import admit_attachments
from prism_harness.blank_text import is_empty
from prism_harness.errors import HarnessError, _name_the_started_calls
from prism_harness.events import (
    HarnessEvent,
    HarnessEvents,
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
from prism_harness.modes import AgentMode, ModeRegistry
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
from prism_harness.plan_steps import (
    ASKED_FOR_PLAN,
    claimed_steps,
    live_steps,
    plan_steps_of,
    plan_stopped,
    plan_stopped_in,
    resumed_steps,
    standing_steps,
    working_for,
    works_for,
)
from prism_harness.plans import budget as plan_budget
from prism_harness.plans.refusal import PlanRefused
from prism_harness.plans.service import Plans
from prism_harness.resume_rows import (
    CALL_BINDING,
    EVERY_CALL_UNSUPPLIED,
    NOT_STARTED_RESULT,
    NOT_THE_APPROVED_CALL,
    as_ran,
    binds,
    carried_agent_spend,
    decided_unresolved_ids,
    ended_by_start_row,
    park_record_contradicts,
    paused_approval_row,
    paused_run_steps,
    pending_approval_ids,
    requested_step,
    step_calls,
    unsupplied_at_park,
)
from prism_harness.run_budgets import allowance, fail_closed, steps_used
from prism_harness.run_starts import StartRefused, gate
from prism_harness.run_trees import RunTrees, kept_refs, saved_refs
from prism_harness.scope import as_scope
from prism_harness.session import (
    CHILD_TURN_LIVE,
    Session,
    outside_any_start,
    renew_turn_leases,
)
from prism_harness.structured import schema_name, schema_problems
from prism_harness.subagents import (
    MAX_DEPTH,
    ChildBinding,
    RunBudget,
    RunContext,
    binding_route,
)
from prism_harness.thread import (
    _BY_HARNESS,
    _HARNESS_RECORDING,
    Thread,
    ThreadMessage,
    _as_read,
    _record_in_run,
    _without_copied_rows,
)
from prism_harness.thread_rows import (
    ANSWERS_STEP,
    ARGUMENTS_AS_SENT,
    INTERRUPTED,
    NOT_OPEN,
    REPEATED_CALL_ID,
    REPLACED_BY_LATER_STEP,
    REPLACED_STEP,
    STARTED_KEY,
    UNUSABLE_ARGUMENTS_RECORD,
    UNWRITABLE_RESULT,
    ToolCallInput,
    _asking_steps,
    _has_started,
    _standing_decisions,
    ambiguous_calls,
    approval_run_steps,
    approval_tool_scope,
    approved_before_starts,
    as_stored_call,
    asked_calls,
    assistant_row,
    call_again,
    call_told,
    calls_of_a_switched_reply,
    calls_that_may_have_run,
    copies_of_waiting_calls,
    decided_since,
    has_its_own_id,
    has_open_started,
    is_no_call,
    is_open,
    last_step_results,
    last_step_superseded,
    lost_its_question,
    not_for_the_application,
    open_calls,
    own_approvals,
    own_approvals_of,
    paired_requests,
    questions_that_name_no_call,
    ran_without_asking,
    refusal_not_stored,
    refused_in_step,
    refused_questions,
    repeatable_results,
    repeats_call_ids,
    replaced_steps,
    replay_view,
    several_with_an_empty_id,
    several_without_an_id,
    started_calls,
    started_row,
    step_answers,
    step_position,
    superseded_at,
    takes_decision,
    thread_view,
    told_again,
    tool_result_entry,
    tool_result_row,
    unclear_answers,
    unusable_stored_calls,
    what_a_tool_said,
    without_declined_blocks,
)
from prism_harness.tool_arguments import usable_arguments
from prism_harness.tool_policy import ToolPolicy, args_digest, tool_declaration
from prism_harness.tools import (
    AuthorizedTool,
    HarnessTool,
    ToolAuthorizer,
    ToolRegistry,
    subagent_of,
)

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

#: The keys of the sessions whose failed run was told of while a subagent starts in
#: this context, so that its failure is told once.
FAILURES_TOLD: ContextVar[set[str] | None] = ContextVar("prism_harness_failures_told", default=None)

#: The run leases (by token) of the turns whose approved calls are being carried out
#: in this context. A turn one of those calls starts on its own session is refused at
#: once.
_CARRYING_OUT: ContextVar[frozenset[str]] = ContextVar(
    "prism_harness_carrying_out", default=frozenset()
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


#: What a provider calls the errors it answers with before it generates anything.
_REFUSALS = (
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
)


def _was_refused(error: BaseException) -> bool:
    """Whether the provider refused the request before it generated anything, so
    that it costs nothing. Read as prism-ai-core's errors say it; of any other
    error it is not known."""
    if getattr(error, "status", None) not in (400, 401, 403, 404):
        return False
    try:
        return json.loads(getattr(error, "body", ""))["error"]["type"] in _REFUSALS
    except (TypeError, ValueError, LookupError, RecursionError):
        return False


class _RunStopped(Exception):
    """The run was cancelled, or its time was over, before an approved call started."""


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
        record_approval(session, approval_id, approved, reason)
        self._plans.decided(session)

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
        session._cached_state = None
        mode = self._modes.for_agent(session.agent).resolve(
            mode_name if mode_name is not None else session.mode()
        )
        return self._offer(session, mode)[1]

    def _subagents_elsewhere(
        self, session: Session, mode: AgentMode, names: Sequence[str]
    ) -> dict[str, Any]:
        """As the keyword ``absent`` of the registry: the subagents among ``names`` that
        another mode of the session's agent declares, and ``mode`` not. No keyword where
        there is none."""
        absent = self._modes.for_agent(session.agent).subagent_names() - mode.subagents.keys()
        if "*" not in names:
            absent &= set(names)
        return {"absent": absent} if absent else {}

    def _offer(
        self, session: Session, mode: AgentMode, requested: Sequence[str] | None = None
    ) -> tuple[list[HarnessTool], list[dict[str, str]]]:
        def resolve(view: Session) -> tuple[list[HarnessTool], list[dict[str, str]]]:
            names = (
                _narrowed_tools(mode.tools, requested)
                if session.agent is not None or self._narrow_requested_tools
                else (requested or mode.tools)
            )
            detailed = self._tools.resolve_detailed(
                names, view, **self._subagents_elsewhere(session, mode, names)
            )
            tools = {
                name: entry.tool
                for name, entry in detailed.items()
                if self._subagent_counts(mode, mode, entry.tool)
            }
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
    ) -> AgentResponse:
        """Run a turn.

        An EMPTY prompt is meaningful and not an error: it is how a run resumes
        after an approval, because the conversation already contains the
        request, the decision, and everything before them. A new prompt there
        would be a second instruction competing with the one the tool call came
        from.

        ``additional_content`` is media sent with the prompt. See
        :func:`prism_harness.attachments.admit_attachments` for what is refused.
        """
        return self._turn(session, prompt, tool_names, context, additional_content)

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
        # ``nested``: a turn a tool starts on the session its own run is on.
        with (
            outside_any_start(),
            session.run_lease(self.lock_ttl(session), prompt != "") as nested,
        ):
            if nested is not None and (
                nested.token in _CARRYING_OUT.get()
                or _approved_waiting(session.thread()._entries())
            ):
                # One of that run's calls has a person's yes. A turn here would
                # end that call or carry it out in its place, so it is refused at
                # once and stores nothing: the yes stays for the outer run.
                raise HarnessError.session_locked(session.key(), 0)
            with working_for(self._plan_steps_for(session, prompt, context)):
                return self._run_turn(
                    session, prompt, tool_names, context, additional_content, schema
                )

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
    ) -> AgentResponse:
        # Refused before a run exists: a bad attachment is a mistake in the call,
        # and it should not cost a run, events or budget.
        attachments = admit_attachments(prompt, additional_content)
        kind = self._trees.context_kind(context)
        # A runner start names the child's mode on its context: the session's
        # mode is written only once the start is committed (G-387 start gate).
        start = self._trees.start_of(context) if kind == "runner" else None
        start_mode = start.get("mode") if start is not None else None
        # The application may keep one session object over several turns. What it
        # read in an earlier one is dropped: another worker may have switched or
        # forgotten the mode, the model or the provider since.
        session._cached_state = None
        if kind != "runner":
            session._keep_stored_mode()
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
        # The run a step stored without the declaration may have asked in, before this
        # one takes its place.
        asked_in = session.run()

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
        # Set at the task-row write itself: the in-memory fact that the
        # start's task row is in the thread (G-387 round 13). Read before any
        # undo, never a store read.
        task_recorded = [False]
        called: list[str] = []
        # Each call whose tool was entered, or whose start is stored.
        underway: list[ToolCallInput] = []
        # From here the run has begun: everything it does, its RunStarted
        # included, is inside this try (G-387 round 12), so whatever raises
        # (a store write, a listener's BaseException, an emit that throws)
        # fails THIS run by class name, releases its holds and ends it with
        # RunFailed, a root run as much as a runner start.
        try:
            # Recorded before any tool can run, so a child started from this
            # turn finds it; dropped when the run finishes.
            self._trees.record(session, run_id, member, run)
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
                wanted = list(tool_names) if tool_names else mode.tools
                resolved = self._tools.resolve(
                    wanted, session, **self._subagents_elsewhere(session, mode, wanted)
                )
                resolved = {
                    name: tool
                    for name, tool in resolved.items()
                    if self._subagent_counts(mode, mode, tool)
                }
                offered = (
                    self._authorizer.allowed(session, resolved)
                    if self._authorizer is not None
                    else list(resolved.values())
                )
            else:
                offered = self._offer(session, mode, tool_names)[0]
            read_rows, held, read = thread._snapshot()
            stored = _without_copied_rows(read_rows)
            scope = approval_tool_scope([entry.message for entry in read], read)
            # A step whose record of the tools that were supplied when it was
            # stored cannot be read, or contradicts the names beside it, can only
            # be DENIED: with at least one of its open calls denied, every open
            # call is closed as not run and the run moves on. Approving it, or
            # deciding nothing, is refused, with nothing written and nothing run.
            # A step stored without such a record is not one of these. This read
            # holds no lock: the resolver judges the step again under it.
            if prompt == "":
                work = self._unresolved(read, mode)
                if (
                    work is not None
                    and _only_deniable(_row_at(read_rows, held, work[7]))
                    and not _denies(work)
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
                    session, mode, kind, context, prompt, stored, saved_binding, read
                )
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
            # tool its scope names is offered PERSON-GATED for the whole resumed
            # run: a call to one runs only on a person's recorded approval of
            # that exact call; neither the mode's gate setting nor the host's
            # tool policy waives it.
            person_gated: frozenset[str] = frozenset()
            if scope is not None:
                names, legacy = scope
                if legacy:
                    person_gated = frozenset(names)
                    logging.getLogger(__name__).warning(
                        "Pending approval has no valid stored tool scope; offering approved requests only."
                    )
                offered = [
                    tool
                    for tool in offered
                    if tool.name in names and ("*" in mode.tools or tool.name in mode.tools)
                ]
            offered, plan_gates = self._with_plan_tools(session, mode, offered, scope)
            if started is None and (run.ledger.cancelled or _time_spent(run)):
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
                    underway,
                    schema,
                    tool_names,
                    system_prompt,
                    plan_gates,
                    person_gated=person_gated,
                )

            # Decisions recorded since the run stopped are acted on FIRST, before
            # a new prompt is recorded, so the results land after the calls they
            # answer rather than after the new turn. By a runner start only when
            # every question of the child was answered as it began: its task row
            # ends every call that is still open. Never by a message sent beside
            # another run that is still live: it carries nothing out, and its row
            # is refused while that run's step has an open call.
            answered = started is not None and bool(started["answers"])
            if (started is None or answered) and not (
                prompt != "" and session._beside_a_live_run()
            ):
                # Beside a new message, a subagent an approved call starts still
                # spends from the budget of the run that asked for it.
                asked_before = (
                    prompt != ""
                    and kind in ("none", "metadata")
                    and session.child_refs() is None
                    and _approved_waiting(read)
                )
                with (
                    self._as_the_run_that_asked(session, mode, run, run_id, stored, read)
                    if asked_before
                    else nullcontext()
                ):
                    offered = self._resolve_approvals(
                        session,
                        mode,
                        offered,
                        run,
                        run_id,
                        called,
                        underway,
                        scope is not None and scope[1],
                        tool_names,
                        plan_gates,
                        asked_in,
                    )

            # A run stopped before an approved call takes no new message either:
            # stored behind the call, it would close it, and the approval stands.
            if (
                started is None
                and prompt != ""
                and not (
                    run.ledger._stopped(run.budget)
                    and self._unresolved(thread._entries(), mode) is not None
                )
            ):
                thread.record([_user_row(prompt, attachments)], run_id, _HARNESS_RECORDING)

            if (
                answered
                and run.ledger._stopped(run.budget)
                and self._unresolved(thread._entries(), mode) is not None
            ):
                # Stopped before it carried an answer out: its task would end the
                # call, so it is not stored either, and the answer stays.
                if run.ledger.cancelled:
                    raise StartRefused("cancelled", "cancelled")
                raise StartRefused("time", "exhausted")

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
                underway,
                schema,
                tool_names,
                system_prompt,
                plan_gates,
                read_rows=len(read_rows),
                person_gated=person_gated,
            )
        except Exception as error:
            with suppress(Exception):
                _name_the_started_calls(error, [(call.name, call.id) for call in underway])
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
            _quietly(lambda: session.fail_run(run_id, failure))
            _quietly(lambda: self._plans.after_turn(session))
            # The holds released BEFORE RunFailed (G-387 round 12): a
            # listener never observes, or races, a hold about to go, and its
            # own BaseException cannot skip the release.
            _quietly(lambda: self._settle_child(session, run_id))
            _quietly(lambda: self._trees.finished(session, run_id))
            _quietly(
                lambda: self._emit(
                    RunFailed(
                        run_id=run_id,
                        session_key=session.key(),
                        failure=failure,
                        steps=run.ledger.steps,
                        at=_now(),
                        harness_agent=session.agent,
                    )
                )
            )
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
            _quietly(lambda: session.fail_run(run_id, failure))
            # The plan reads the thread the run left, as on every other exit
            # (G-387 round 13).
            _quietly(lambda: self._plans.after_turn(session))
            _quietly(lambda: self._settle_child(session, run_id))
            _quietly(lambda: self._trees.finished(session, run_id))
            # Last: a listener's own BaseException cannot skip the holds.
            _quietly(
                lambda: self._emit(
                    RunFailed(
                        run_id=run_id,
                        session_key=session.key(),
                        failure=failure,
                        steps=run.ledger.steps,
                        at=_now(),
                        harness_agent=session.agent,
                    )
                )
            )
            raise
        finally:
            if turn_token is not None:
                _TURN_RUN.reset(turn_token)
            leave_own()
            run.ledger.record_calls(len(called))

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
        if pending_approval_ids(stored):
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
            False,
        )
        decided = gate(
            {
                "task": start.get("task", prompt),
                "too_deep": context.too_deep() or run.too_deep(),
                "cancelled": any(bool(each.ledger.cancelled) for each in contexts),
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

        # Whether a person has answered every question the child waits on and nothing
        # has carried the answers out yet: this start does so before its task.
        answers = False

        def recheck() -> None:
            # Under (b)'s lock: the child's pending approvals re-read with the
            # gate's answerability rule, so an approval a person can answer,
            # parked since the gate read, refuses the start. Read before this
            # start's own records replace the child's: what the child was started
            # under says whether an answer to it still counts.
            nonlocal answers
            rows = session.thread().rows()
            waiting = bool(pending_approval_ids(rows))
            if not waiting and not decided_unresolved_ids(rows):
                return
            decidable = _decidable(session, rows)
            if waiting and decidable:
                raise StartRefused("child_waiting", "denied")
            answers = decidable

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
                    works_for(),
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
            "answers": answers,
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
        turn = _user_row(prompt, attachments)
        ended: list[ToolCallInput] = []

        def record(live: Session) -> None:
            rows: list[dict[str, Any]] = []
            thread = live.thread()
            entries = thread._entries()
            work = self._unresolved(entries, mode)
            # The calls of a step the application recorded are not said to have
            # not run: it may have run them. The task row ends them all the same.
            if work is not None and next(
                entry.harness for entry in entries if entry.position == work[7]
            ):
                calls, results, decisions, approval_ids, _, _, _, position = work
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
                rows.append({**ended_row, ANSWERS_STEP: {"position": position}})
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
        read: Sequence[ThreadMessage] = (),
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
                # A run that is resumed is the SAME run, also once it ended out
                # of steps: its count goes on, however many empty sends follow.
                if prompt == "" and context is None and session.child_ceiling() is None:
                    used = approval_run_steps([entry.message for entry in read], read) or 0
            elif found == "forged":
                forged = True
            elif found == "absent" and session.child_ceiling() is not None:
                # A child the runner started on this version always parks with
                # its count; a row without one was not written by it, and is
                # never read as a laxer, legacy measure.
                forged = True
            elif found == "absent":
                used = paused_run_steps(stored) or 0
            else:
                # The larger of the row's count and the transcript's, so a row
                # forged lower than the steps it shows gains nothing.
                assert isinstance(found, int)
                used = max(found, paused_run_steps(stored) or 0)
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
        underway: list[ToolCallInput],
        schema: dict[str, Any] | None = None,
        tool_names: Sequence[str] | None = None,
        system_prompt: str | None = None,
        plan_gates: Mapping[str, PlanTool] | None = None,
        read_rows: int | None = None,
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

            rows, entries, read = thread._snapshot()
            # A NESTED PARK: a newer step on this session, written after this
            # run read the thread by anyone else (a tool's own nested send, a
            # host), waits on approval. Another model step here would answer
            # past it and replace the step its caller was just told is waiting,
            # so the run stops instead, before the provider is asked anything.
            # Waiting counts a DECIDED approval whose call has not run yet:
            # answering past it would void the person's decision as replaced.
            if read_rows is not None and _awaiting(rows):
                newest = requested_step(rows)
                if (
                    newest is not None
                    and newest >= read_rows
                    and not self._own_step(entries, newest, run_id)
                ):
                    raise HarnessError.parked_elsewhere()

            renew_turn_leases(run_id)  # before each model step
            request = LlmRequest(
                system_prompt=mode.system_prompt if system_prompt is None else system_prompt,
                messages=_replay(read),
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
            try:
                response = self._client(request)
            except BaseException as error:
                # The provider may have charged for it, so its cost is unknown.
                if not _was_refused(error):
                    run.ledger.record_cost(None, run.agent)
                raise

            run.ledger.record_steps(1)
            run.ledger.record_cost(response.cost_usd, run.agent)
            # The client's calls, copied once to plain data: every check and the
            # write use only that copy. A call that needs nobody hands its tool the
            # arguments as they were sent, from a second copy made here too.
            response, copies = _plain_response(
                replace(
                    response, tool_calls=[_with_an_id(call) for call in response.tool_calls or ()]
                )
            )
            text = response.text
            finish_reason = response.finish_reason

            given = response.tool_calls
            # A call without id, name and arguments is left out, and the rest goes on.
            holds = [
                not is_no_call(call.id or call.result_id, call.name, call.arguments)
                for call in given
            ]
            if True in holds and False in holds[holds.index(True) :]:
                # An empty call after another one is what a client that streams
                # hands over where the provider switched models partway.
                raise HarnessError.calls_of_two_models()
            received, content = _of_the_serving_model(
                [call for call, one in zip(given, holds, strict=True) if one],
                response.additional_content or {},
                finish_reason,
            )
            if given and not (received or text) and response.structured is None:
                # Nothing is left of the reply, so no row is stored for it.
                if finish_reason in ("error", "unknown"):
                    raise HarnessError.model_step_failed(
                        "error" if finish_reason == "error" else "unknown"
                    )
                if schema is not None:
                    self._assert_document(schema, response)
                return self._finish(session, run_id, called, finish_reason, text, run, None)

            # Two calls under one id: no result and no answer could say whose it is.
            # The whole reply is refused before any of it is stored, asked or run. A
            # call without an id shares none, and a reply that failed runs nothing.
            if finish_reason not in ("error", "unknown"):
                ids = [call.id for call in received if not is_empty(call.id)]
                if len(set(ids)) != len(ids):
                    raise HarnessError.duplicate_tool_call_id()

            # A call without a name names no tool, so no person can decide it. The
            # whole reply is refused before any of it is stored, asked or run.
            for unnamed in received:
                if is_empty(unnamed.name):
                    raise HarnessError.tool_not_available(
                        unnamed.name, [tool.name for tool in offered]
                    )

            response = replace(response, tool_calls=received, additional_content=content)
            # A client can hand back arguments it could not parse. Such a call is
            # recorded with none, asks nobody and runs nothing: the model is told.
            # So are arguments whose digest cannot be computed: every decision
            # about a call is recorded with that digest, and one that could not
            # be would fail the call's approval on every later send().
            calls = [_call_input(call) for call in received]
            as_sent = [copies[id(call)] for call in received]
            # The step sealed ONCE, as it will be stored (as_ran): every
            # decision below is made on this row and this row is what is
            # written, so a call it records as unusable (its own arguments,
            # or a provider item carrying ones that cannot be used) never
            # runs. What was checked is what is stored.
            sealed = _sealed_step(response, calls)
            unusable = {
                call.id for call in received if not _digestible(usable_arguments(call.arguments))
            } | {
                stored["id"]
                for stored in sealed["tool_calls"]
                if isinstance(stored, dict) and stored.get("arguments_malformed") is True
            }
            failed_finish = finish_reason in ("error", "unknown")
            # Whether a person is asked is the mode's answer now, not the answer
            # it gave when the run began.
            asking = self._mode_now(session, mode) if calls and not failed_finish else mode
            # A decision names its call by id. With several calls without one,
            # nobody is asked: the calls that need a person do not run, and the
            # model reads that it can call each again.
            several = sum(is_empty(call.id) for call in calls) > 1
            # The host policy is read per call, never cached for the run, so a
            # replacement applies from the next call.
            auto_allowed: list[ToolCallInput] = []
            gated: list[ToolCallInput] = []
            # What the call policy said of a plan tool's call: asked once a call.
            answered: dict[int, bool] = {}
            for place, call in enumerate([] if failed_finish else calls):
                if call.id in unusable:
                    continue
                if call.name in person_gated:
                    # Asked about on the resumed step with no trusted offer: a
                    # person decides this exact call.
                    gated.append(call)
                    continue
                gate = gates.get(call.name)
                if gate is not None and not self._plans.enabled_for(session, asking.name):
                    # Its mode has no plans now: the call is refused when its turn
                    # comes, and nobody is asked.
                    continue
                if gate is not None:
                    # A plan tool decides for itself, with these arguments. The
                    # host's call policy first: a call it forbids records
                    # nothing, asks no one, and is refused when it runs.
                    answered[place] = self._authorizer is None or self._authorizer.allows_call(
                        session, gate, dict(call.arguments)
                    )
                    if gate.requires_approval(dict(call.arguments), answered[place]):
                        gated.append(call)
                    continue
                if not asking.needs_approval(call.name):
                    continue
                declared = _offered(offered, call.name)
                if declared is not None and self._tool_policy.allows(declared):
                    auto_allowed.append(call)
                else:
                    gated.append(call)
            # An approval of one of these would expire at once: nobody is asked.
            expiring = ambiguous_calls(assistant_row("", calls), content)
            asked = [call for call in gated if not several and call.id not in expiring]
            requests: list[dict[str, Any]] = [
                {
                    "approval_id": f"apr_{uuid.uuid4().hex}",
                    "tool_call_id": call.id,
                    "arguments_format": ARGUMENTS_AS_SENT,
                }
                for call in asked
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

            row = assistant_row(response.text, calls, metadata, requests)
            # The calls and items exactly as sealed above, the ones every
            # check read (the thread's own seal of this row is a no-op).
            row["tool_calls"] = sealed["tool_calls"]
            if requests:
                row["harness_tool_names"] = [tool.name for tool in offered]
                # What each question is about: a yes starts nothing else.
                row[ASKED_SUBAGENTS] = asked_subagents(mode, [call.name for call in asked])
                # The plan steps these questions are asked for: once their plan is
                # cancelled or replaced, no answer to them starts a call.
                if steps := works_for():
                    row[ASKED_FOR_PLAN] = [dict(step) for step in steps]
                # The steps this run has used, children included, and what
                # its allowance leaves (G-387): the facts its resume reads,
                # from the allowance recorded when it began and what its
                # ledger gained since. harness_steps_used is what decides the
                # resume; harness_steps_left is reported, never read.
                parked_as = self._trees.member(run_id)
                allotted = parked_as.get("allowance") if parked_as is not None else None
                if parked_as is not None and isinstance(allotted, dict):
                    took = run.ledger.steps - int(parked_as["begin_steps"])
                    at_park = _allowance(
                        {**allotted["facts"], "took": took}, bool(allotted["forged"])
                    )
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
            [recorded_step] = thread.record([row], run_id, _HARNESS_RECORDING)
            # Where this step sits: every result row the harness writes for it
            # names it, so a step recorded while a call runs never takes its
            # results.
            step_position = recorded_step.position
            answers = {ANSWERS_STEP: {"position": step_position}}

            if failed_finish:
                # Refuse, rather than queue, every call so a later resume
                # cannot dispatch a failed response's requests.
                if calls:
                    thread.record(
                        [
                            {
                                **tool_result_row(
                                    [
                                        tool_result_entry(
                                            call, f"Not run: model step failed ({finish_reason})."
                                        )
                                        for call in calls
                                    ]
                                ),
                                **answers,
                            }
                        ],
                        run_id,
                        _HARNESS_RECORDING,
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
            # The calls of this step whose start this run stored.
            began_now: list[ToolCallInput] = []

            for call in asked:
                self._tool_decision(
                    ToolApprovalAsked, session, run_id, call, _offered(offered, call.name), "person"
                )

            again = told_again(calls)
            # What each call that will not run whatever happens reads, by its place.
            not_run: dict[int, str] = {}
            for place, call in enumerate(calls):
                if call in gated:
                    if several:
                        not_run[place] = call_again(call.name)
                    elif call.id in expiring:
                        not_run[place] = not_for_the_application(call.name)
                elif call.id in unusable:
                    not_run[place] = (
                        f"Not run: the arguments for {call.name} are not a JSON object."
                    )
                elif place in again:
                    # The same call told twice: nothing tells it from two calls,
                    # so it runs once.
                    not_run[place] = REPEATED_CALL_ID

            for place, call in enumerate(calls):
                if place in not_run:
                    results.append(tool_result_entry(call, not_run[place]))
                    continue
                if call in gated:
                    continue

                if run.ledger._stopped(run.budget):
                    results.append(tool_result_entry(call, _RUN_STOPPED))
                    continue

                # How far this call came: its start was tried, and stored.
                tried = began = False
                try:
                    # Read right before the call: an earlier call of this step may
                    # have taken long enough for the mode to be switched.
                    now = self._mode_now(session, mode)
                    available = self._allowed_now(
                        session,
                        now,
                        self._in_mode(session, mode, now, offered, tool_names, gates),
                        call.name,
                    )
                    if not available and any(tool.name == call.name for tool in offered):
                        results.append(tool_result_entry(call, _not_available(call.name)))
                        continue
                    if call in auto_allowed:
                        # Checked again at the moment it would run: a revoke since
                        # the step began refuses it rather than letting it stand.
                        declared = _offered(offered, call.name)
                        if declared is None or not self._tool_policy.allows(declared):
                            self._tool_decision(
                                ToolDenied, session, run_id, call, declared, "policy"
                            )
                            results.append(tool_result_entry(call, _POLICY_REVOKED))
                            continue
                    elif call.name not in gates and now.needs_approval(call.name):
                        results.append(tool_result_entry(call, _needs_a_person(call.name)))
                        continue

                    given_as = as_sent[place]
                    told = None if given_as is None else replace(call, arguments=given_as)
                    arguments = None if told is None else _for_the_tool(told)
                    if told is None or arguments is None or not agrees(arguments, call.arguments):
                        results.append(tool_result_entry(call, _not_copied(call.name)))
                        continue

                    called.append(call.name)
                    tool, allowed = _ask_the_policy(available, told, answered.get(place))
                    if tool is None:
                        raise HarnessError.tool_not_available(
                            call.name, [candidate.name for candidate in offered]
                        )
                    if allowed is None:
                        called.pop()
                        results.append(tool_result_entry(call, _not_copied(call.name)))
                        continue
                    if not allowed:
                        raise HarnessError.call_not_authorized(call.name)
                    # And once more: the mode may have been switched while a policy was asked.
                    if said := self._mode_refuses(
                        session,
                        mode,
                        offered,
                        tool_names,
                        call.name,
                        approved=call in auto_allowed,
                        plan_tools=gates,
                    ):
                        called.pop()
                        results.append(tool_result_entry(call, said))
                        continue
                    if run.ledger._stopped(run.budget):
                        called.pop()
                        results.append(tool_result_entry(call, _RUN_STOPPED))
                        continue
                    # WRITE-AHEAD, as for an approved call: the start is stored in
                    # one write with the check that the call is still open, so one
                    # that ran and whose result then failed to be stored reads
                    # that it may have run, and one that a later step or message
                    # replaced, or that has a result already, never runs.
                    begun = sum((one.id, one.name) == (call.id, call.name) for one in began_now)
                    tried = True
                    try:
                        unstarted = self._start_ungated(thread, run_id, step_position, call, begun)
                    except Exception:
                        called.pop()
                        raise
                    if unstarted is not None:
                        called.pop()
                        if unstarted:
                            results.append(tool_result_entry(call, unstarted))
                        continue
                    if call in auto_allowed:
                        self._tool_decision(
                            ToolAutoAllowed,
                            session,
                            run_id,
                            call,
                            _offered(offered, call.name),
                            "policy",
                        )
                    began_now.append(call)
                    underway.append(call)
                    began = True
                    results.append(self._invoke(tool, call, arguments))
                except Exception:
                    # The calls before this one are done, and their results are kept
                    # where the store takes them. The calls behind it were never tried:
                    # each reads that it did not start, unless it waits for a person.
                    # This error is the one raised.
                    behind = [
                        tool_result_entry(other, not_run.get(at, NOT_STARTED_RESULT))
                        for at, other in enumerate(calls)
                        if at > place and other not in asked
                    ]
                    with suppress(Exception):
                        thread._append(
                            partial(
                                _outcomes_at_an_error,
                                results=results,
                                failed=None if began else call,
                                starts=sum(_same_name(one, call) for one in began_now)
                                if tried
                                else None,
                                behind=behind,
                                position=step_position,
                            ),
                            run_id,
                            _BY_HARNESS,
                        )
                    raise

            if results:
                thread.record([{**tool_result_row(results), **answers}], run_id, _HARNESS_RECORDING)

            if requests:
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
                latest, latest_entries = thread.snapshot()
                still = set(pending_approval_ids(latest))
                own_now = _at_position(latest, [e.position for e in latest_entries], step_position)
                if own_now is None or requested_step(latest) != own_now:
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
                    why = "parked_elsewhere" if _awaiting(latest) else "replaced"
                    session.complete_run(run_id, why, called)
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
                    for call, request in zip(asked, requests, strict=True)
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
    def _start_ungated(
        thread: Thread, run_id: str, position: int, call: ToolCallInput, begun: int
    ) -> str | None:
        """Store the start of a call the step runs at once, in one write with the
        check that it is still open. None when it was stored; else, with nothing
        written, what the call reads: the text of a replaced call, or nothing at
        all when it has an outcome already. ``begun``: how many calls of this
        step told the same way (no id, the same tool) this run started before."""
        said = ""

        def start(entries: list[ThreadMessage]) -> dict[str, Any] | None:
            nonlocal said
            at = next((i for i, entry in enumerate(entries) if entry.position == position), None)
            if at is None:
                return None
            # Read without the starts, which name a call by id and tool only: the
            # started ones among calls told the same way are counted instead.
            told = (call.id, call.name, None)
            ours = sum(_starts(entry, position, call) for entry in entries)
            rest = [entry for entry in entries if not _starts(entry, position, call)]
            same = [
                one
                for one in entries[at].message.get("tool_calls") or ()
                if isinstance(one, dict) and (one.get("id"), one.get("name")) == told[:2]
            ]
            if ours != begun or open_calls(rest, position).count(told) != len(same):
                return None
            if superseded_at(entries, at) != -1:
                said = REPLACED_BY_LATER_STEP
                return None
            return started_row(call.id, call.name, None, position)

        return None if thread._record_start(start, run_id) else said

    def _mode_now(self, session: Session, began: AgentMode) -> AgentMode:
        """The mode the session is in at this moment. Another worker, or a tool
        of this run, may have switched it since the run began, or changed what it
        allows. A session that stores none, or forgot it meanwhile, stays in the
        one the run began with: another default counts from the next run."""
        stored = session._stored_mode()
        name = began.name if stored is None else stored
        return self._modes.for_agent(session.agent).resolve(name)

    def _mode_refuses(
        self,
        session: Session,
        began: AgentMode,
        offered: Sequence[HarnessTool],
        requested: Sequence[str] | None,
        name: str,
        approved: bool,
        plan_tools: Container[str] = (),
    ) -> str | None:
        """What the model reads when the mode of this moment does not let an
        offered tool run: it no longer has it, or it now asks a person."""
        now = self._mode_now(session, began)
        held = self._in_mode(session, began, now, offered, requested, plan_tools)
        if not any(tool.name == name for tool in held):
            return _not_available(name)
        if approved or name in plan_tools or not now.needs_approval(name):
            return None
        return _needs_a_person(name)

    @staticmethod
    def _subagent_counts(began: AgentMode, mode: AgentMode, tool: HarnessTool) -> bool:
        """Whether a tool of a run that began in ``began`` may stand for what ``mode``
        has under its name. A subagent comes with the mode that declares it, whatever
        else that mode lists: its tool counts only for the same whole declaration. One
        that neither mode declares is a tool like any other."""
        before, now = began.subagents.get(tool.name), mode.subagents.get(tool.name)
        return (before is None and now is None) or (subagent_of(tool) or before) == now

    def _in_mode(
        self,
        session: Session,
        began: AgentMode,
        mode: AgentMode,
        offered: Sequence[HarnessTool],
        requested: Sequence[str] | None,
        plan_tools: Container[str] = (),
    ) -> list[HarnessTool]:
        """Of the tools a run that began in ``began`` offers, those ``mode`` has. The
        plan tools are beside the mode's list: each decides for itself, and they are
        there while the mode has plans."""
        plans = self._plans.enabled_for(session, mode.name)
        held = [
            tool
            for tool in offered
            if (plans if tool.name in plan_tools else self._subagent_counts(began, mode, tool))
        ]
        narrows = session.agent is not None or self._narrow_requested_tools
        if requested and not narrows:
            # The host named the tools itself, whatever the mode has.
            return held
        return [
            tool
            for tool in held
            if "*" in mode.tools or tool.name in mode.tools or tool.name in plan_tools
        ]

    def _allowed_now(
        self, session: Session, mode: AgentMode, offered: Sequence[HarnessTool], name: str
    ) -> list[HarnessTool]:
        """The tool ``name``, when the offer policy allows it at this moment. The
        permission may have gone since the run began, or with the mode."""
        found: list[HarnessTool] = []
        for tool in offered:
            if tool.name != name:
                continue
            if not isinstance(tool, AuthorizedTool):
                found.append(tool)
                continue
            if session.agent is None and not self._narrow_requested_tools:
                view = copy(session)
                view._cached_state = None
                allowed = tool.allowed_now(view)
            else:
                allowed = session.resolve_read_only(mode.name, tool.allowed_now)
            if allowed and type(tool) is not AuthorizedTool:
                # A wrapper class of the application stays the tool that runs.
                allowed = [tool]
            found += allowed
        return found

    def _resolve_approvals(
        self,
        session: Session,
        mode: AgentMode,
        offered: list[HarnessTool],
        run: RunContext,
        run_id: str,
        called: list[str],
        underway: list[ToolCallInput],
        legacy_diagnostic_emitted: bool,
        tool_names: Sequence[str] | None = None,
        plan_tools: Container[str] = (),
        asked_in: Mapping[str, Any] | None = None,
    ) -> list[HarnessTool]:
        """Act on the decisions recorded for the last turn that stopped for a person.

        The model is NOT asked again. Asked again, a provider issues the call
        afresh under a new id, and a decision recorded against the old one never
        matches. The calls that stopped the run are answered where they are:

        - approved: run, once;
        - denied: the reason, as the result the model sees;
        - no decision: refused, "No approval response provided". Record every
          decision before resuming.

        A call that has a result here is not started, whatever its decision says.
        One tool result row is recorded in each round that settles a call. It holds the
        results of the step, as far as each names its call by id and tool, and the decisions
        stored when the round began, without a yes to a question the step did not ask first.

        Once the run is cancelled or its time is over, no approved call starts:
        it and the calls after it stay open, their decisions stored, for a later run.
        """
        # A read without the lock first: nearly every send() has nothing to
        # resolve and should not wait on the session lock to find that out.
        # A started call with no result may still be running, so a send then
        # also waits on the lock, as it did while that call was pending.
        seen = session.thread()._entries()
        if (
            self._unresolved(seen, mode) is None
            and not self._replaced(seen, mode)
            and not has_open_started(seen)
        ):
            return list(offered)

        # Then under the session lock, reading again inside it. Two workers
        # resuming the same session at once would otherwise both find the
        # approved call with no result, and both run it. The second now waits,
        # finds the result the first recorded, and runs nothing. If it cannot get
        # the lock it raises, and nothing runs.
        began = mode

        def resolve(
            live: Session,
            offered: Sequence[HarnessTool] = tuple(offered),
            before: tuple[object, ...] | None = None,
        ) -> list[HarnessTool]:
            # The mode may have been switched while this worker waited.
            mode = self._mode_now(live, began)
            # An earlier parked step that a later step followed is answered
            # first, once: each of its gated calls with no result gets one, and
            # none of its decisions runs anything.
            replaced = self._replaced(live.thread()._entries(), mode)
            if replaced:
                live.thread()._append(
                    lambda entries: [
                        {
                            **tool_result_row(
                                [tool_result_entry(_stored_call(row), text) for row, text in rows]
                            ),
                            REPLACED_STEP: {"position": position},
                        }
                        for position, rows in self._replaced(entries, mode)
                    ],
                    run_id,
                    _BY_HARNESS,
                )
                for row, text in [one for _, rows in replaced for one in rows]:
                    if text == REPLACED_BY_LATER_STEP:
                        self._tell(ToolDenied, live, run_id, _stored_call(row), None, "policy")

            # ONE read of the thread for everything judged below. The start of a
            # call and the row with the outcomes are judged again on what is
            # stored when they are written.
            read_rows, held, entries = live.thread()._snapshot()
            work = self._unresolved(entries, mode)

            if work is None:
                # A paused step whose calls may have run runs nothing here, and
                # still bounds the tools of this run.
                rows = entries
                paused = approval_tool_scope([entry.message for entry in rows], rows)
                return [tool for tool in offered if paused is None or tool.name in paused[0]]

            calls, results, decisions, approval_ids, scope, ambiguous, repeated, step = work
            # A step the application recorded: it may have run a call of a tool
            # that takes no approval in the current mode itself.
            by_application = any(entry.position == step and not entry.harness for entry in entries)
            # Asked by an earlier version about several calls without an id. The
            # model may call again, unless a person refused one of them: it then reads
            # the reason, which may be about either call.
            asking_row = next(entry for entry in entries if entry.position == step)
            asking = asking_row.message
            asked_row = _row_at(read_rows, held, step)
            deny_only = _only_deniable(asked_row)
            several = several_without_an_id(asking)
            several_empty = several_with_an_empty_id(asking)
            given = [decisions.get(r["approval_id"]) for r, _ in paired_requests(asking)]
            denied = [decision for decision in given if decision and not decision["approved"]]
            reasons = list(dict.fromkeys(d["reason"] for d in denied if d["reason"]))
            # Bind calls, decisions and scope from the same locked snapshot.
            # A concurrent narrower approval also bounds the continuation.
            if scope is not None and scope[1] and not legacy_diagnostic_emitted:
                logging.getLogger(__name__).warning(
                    "Pending approval has no valid stored tool scope; offering approved requests only."
                )
            bounded = [tool for tool in offered if scope is not None and tool.name in scope[0]]
            judged = (step, [(row["id"], row["name"]) for row in calls], approval_ids, decisions)
            if judged == before:
                # Nothing changed since the round before: another one would end the same.
                return bounded
            resolved: list[dict[str, Any]] = []
            # The questions nobody answered about a call whose tool takes no approval now.
            unanswered: set[str] = set()
            # The calls this turn started, or refused right after recording that.
            began_here: list[bool] = []
            # What ended the turn at one of the calls: raised once the outcomes of
            # the calls before it are stored. A call not reached stays open.
            failure: Exception | None = None
            stopped = False
            earlier = approved_before_starts(entries)
            # What each outcome is told as, once it is stored: by whom, and whether
            # the approval expired. None for a call that started, or may have run.
            told_as: list[tuple[type[ToolDenied | ToolApprovalExpired], str] | None] = []
            # Of this step only: another step's call can have the same id, or none too.
            unusable = unusable_stored_calls(
                [entry.message for entry in entries if entry.position == step]
            ) | {row["id"] for row in calls if not _digestible(row["arguments"])}

            unclear = unclear_answers(entries, step, decisions)
            copies = copies_of_waiting_calls(entries) if by_application else {}

            def asked_about(tool: str, now: AgentMode) -> bool:
                """Whether the step asked about what ``now`` has under this name. Of a
                step the application recorded that is not known. A step without a
                mark counts as stored without the declaration, whatever it says."""
                if asking_row.recorded_as == "application":
                    return True
                return was_asked_about(
                    asking
                    if asking_row.harness
                    else {key: asking[key] for key in asking if key != ASKED_SUBAGENTS},
                    asking_row.run_id,
                    tool,
                    now,
                    self._modes.for_agent(live.agent).subagent_names(),
                    asked_in,
                )

            def not_run(text: str) -> str:
                # The harness only knows that it did not run the call itself.
                return INTERRUPTED if by_application else text

            for row, approval_id in zip(calls, approval_ids, strict=True):
                call = _stored_call(row)
                decision = decisions.get(approval_id) if approval_id is not None else None
                invoked = started = False
                # Read for each call: a plan can be cancelled while one runs. Where that
                # cannot be read, the call neither starts nor gets an outcome.
                plan_ended: str | None = None
                if decision is None or decision["approved"]:
                    try:
                        plan_ended = plan_stopped(live.plan_store(), asking_row)
                    except Exception as error:  # noqa: BLE001 - raised below, once the rest is stored
                        failure = error
                        break
                event: tuple[type[ToolDenied | ToolApprovalExpired], str] | None = (
                    ToolDenied,
                    "policy",
                )

                # The application may have run a call of a step it recorded that
                # nobody was asked about, or whose tool takes no approval now: it is
                # never said not to have run.
                may_have_run = by_application and (
                    approval_id is None or _takes_no_approval(mode, call.name)
                )
                without_id = several and is_empty(call.id)
                empty_id = several_empty and call.id == ""
                # A no to a call of such a step whose id is its own says which call it means.
                own_no: str | None = None
                if (
                    by_application
                    and decision is not None
                    and not decision["approved"]
                    and has_its_own_id(asking, call.id)
                ):
                    own_no = decision["reason"] or "User denied tool execution"

                if said := unclear.get(call.id):
                    resolved.append(tool_result_entry(call, said))
                elif approval_id is None and (step, call_told(row)) in copies:
                    # A copy of a call that waited for a person and never started.
                    unchanged = copies[step, call_told(row)]
                    said = "No approval response provided" if unchanged else INTERRUPTED
                    resolved.append(tool_result_entry(call, said))
                elif repeated and own_no:
                    resolved.append(tool_result_entry(call, own_no))
                elif repeated and (may_have_run or (by_application and without_id)):
                    resolved.append(tool_result_entry(call, INTERRUPTED))
                elif repeated and empty_id and reasons:
                    resolved.append(tool_result_entry(call, refused_in_step(reasons)))
                elif repeated and empty_id and not denied:
                    resolved.append(tool_result_entry(call, call_again(call.name)))
                elif repeated and call.id not in unclear:
                    # A repeated id cannot say which decision answers which
                    # call, so none of the step's gated calls runs.
                    resolved.append(tool_result_entry(call, not_run(REPEATED_CALL_ID)))
                elif _not_supplied(asked_row, call.id):
                    # Nothing supplied its tool when the question was stored, so
                    # nobody could know what it would do: it never runs, whatever
                    # was decided.
                    asked_for = approval_id is not None and not may_have_run
                    said = NOT_OFFERED_RESULT if asked_for else not_run(NOT_OFFERED_RESULT)
                    resolved.append(tool_result_entry(call, said))
                elif plan_ended is not None:
                    resolved.append(tool_result_entry(call, plan_ended))
                elif deny_only and decision is not None and decision["approved"]:
                    # Its step can only be denied: a yes never runs its call.
                    resolved.append(tool_result_entry(call, not_run(UNVERIFIABLE_RESULT)))
                elif decision is not None and decision["approved"] and call.id in unusable:
                    event = None
                    said = not_run(f"Not run: the arguments for {call.name} are not a JSON object.")
                    resolved.append(tool_result_entry(call, said))
                elif (
                    may_have_run
                    and decision is not None
                    and decision["approved"]
                    and call.id in ambiguous
                ):
                    # Not run here, but the application may have run it.
                    resolved.append(tool_result_entry(call, INTERRUPTED))
                elif decision is not None and decision["approved"] and call.id in ambiguous:
                    # The stored step does not show that the reply asked for this
                    # call (ambiguous_calls). Not run; the model is told to call
                    # again, and a new call is a new approval for the person.
                    event = (ToolApprovalExpired, "policy")
                    if by_application:
                        # No outcome is stored for it below, so it is told here.
                        event = None
                        declared = _offered(bounded, call.name)
                        self._tell(ToolApprovalExpired, live, run_id, call, declared, "policy")
                    resolved.append(tool_result_entry(call, not_run(_approval_expired(call.name))))
                elif decision is not None and decision["approved"]:
                    try:
                        now = self._mode_now(live, began)
                        available = self._allowed_now(
                            live,
                            now,
                            self._in_mode(live, began, now, bounded, tool_names, plan_tools),
                            call.name,
                        )
                        refuses = partial(
                            self._mode_refuses,
                            live,
                            began,
                            bounded,
                            tool_names,
                            call.name,
                            approved=True,
                            plan_tools=plan_tools,
                        )
                        tells = partial(
                            self._tell,
                            ToolApproved,
                            live,
                            run_id,
                            call,
                            _offered(bounded, call.name),
                            "person",
                        )
                        if asked_about(call.name, now):
                            entry, invoked, started, by = self._start_and_run(
                                live,
                                available,
                                call,
                                approval_id,
                                step,
                                run_id,
                                run,
                                refuses,
                                tells,
                            )
                        else:
                            # The yes was given for another declaration of the
                            # subagent, or for another tool of this name.
                            entry = tool_result_entry(call, NOT_OFFERED_RESULT)
                            invoked, started, by = False, False, "policy"
                        event = None if started else (ToolDenied, by)
                    except _RunStopped:
                        stopped = True
                        break
                    except Exception as error:  # noqa: BLE001 - raised below, once the rest is stored
                        failure = error
                        break
                    if started:
                        underway.append(call)
                    if invoked:
                        # Only a call that was invoked is reported as called.
                        called.append(call.name)
                    resolved.append(entry)
                elif decision is None and may_have_run:
                    if approval_id is not None:
                        unanswered.add(approval_id)
                    resolved.append(tool_result_entry(call, INTERRUPTED))
                elif decision is None:
                    event = (ToolDenied, "person")
                    resolved.append(tool_result_entry(call, "No approval response provided"))
                else:
                    event = (ToolDenied, "person")
                    resolved.append(
                        tool_result_entry(call, decision["reason"] or "User denied tool execution")
                    )

                if not invoked and approval_id in earlier and decision and decision["approved"]:
                    # Its first approval was recorded by an earlier version with no
                    # record of its start, so it may have run: nothing here says it was not.
                    resolved[-1] = tool_result_entry(call, INTERRUPTED)
                began_here.append(started or invoked)
                told_as.append(None if resolved[-1]["result"] == INTERRUPTED else event)

            left_out = False
            # The places of the outcomes that were stored.
            settled_here: list[int] = []

            def outcomes(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
                # Judged on the rows this one is written after. While a call ran,
                # another turn may have started or answered another call of the
                # step, or a person decided one nobody had: what was made here for
                # such a call is not its outcome.
                nonlocal left_out, settled_here
                if all(entry.position != step for entry in entries):
                    return []  # The conversation was cleared while a call ran.
                decided = decided_since(entries, step)
                still = [
                    call
                    for call in open_calls(entries, step)
                    if call[2] in decisions or call[2] not in decided
                ]
                made: list[tuple[int, dict[str, Any], bool]] = []
                for place, (row, approval_id, entry, ours) in enumerate(
                    zip(
                        calls,
                        approval_ids,
                        resolved,
                        began_here,
                        strict=failure is None and not stopped,
                    )
                ):
                    if (
                        entry["result"] == INTERRUPTED
                        and approval_id not in unanswered
                        and (
                            approval_id is not None
                            or copies.get((step, call_told(row))) is not False
                        )
                    ):
                        # Not stored: the call's own result may still come. Only a changed
                        # copy of a waiting call gets this text, and a call whose question
                        # nobody answered and whose tool takes no approval now. A later
                        # result of the application's is read in its place.
                        continue
                    answer = decisions.get(approval_id) if approval_id is not None else None
                    # A person's no is the call's outcome also when the application
                    # recorded a result for the call while another one ran.
                    refused = (
                        answer is not None
                        and not answer["approved"]
                        and entry["result"] == (answer["reason"] or "User denied tool execution")
                        and refusal_not_stored(entries, step, entry)
                    )
                    waits = (row["id"], row["name"], approval_id) in still
                    if not (ours or waits or refused):
                        left_out = True
                        continue
                    made.append((place, entry, ours or approval_id in decisions))
                # When another round follows, a person may still decide the others.
                kept = [entry for _, entry, settled in made if settled or not left_out]
                settled_here = [place for place, _, settled in made if settled or not left_out]
                if not kept:
                    return []
                # A yes stored before its question is no answer to it, and the step that
                # asks it can stand before this row by now.
                own = own_approvals_of(entries, step)
                told = [
                    each
                    for each in decisions.values()
                    if not each["approved"] or each["approval_id"] in own
                ]
                return [
                    {
                        **tool_result_row([*results, *kept], told),
                        # Marked with the step it answers: a step with tool
                        # calls written while these calls ran must not take
                        # their results.
                        ANSWERS_STEP: {"position": step},
                    }
                ]

            try:
                live.thread()._append(outcomes, run_id, _BY_HARNESS)
                # Told once it is stored, and only of the calls it is stored for.
                for place in settled_here:
                    if (tell := told_as[place]) is not None:
                        denied_call = _stored_call(calls[place])
                        declared = _offered(bounded, denied_call.name)
                        self._tell(tell[0], live, run_id, denied_call, declared, tell[1])
            except Exception:
                if failure is None:
                    raise
            if failure is not None:
                raise failure
            # A decision given meanwhile is acted on now.
            return resolve(live, bounded, judged) if left_out and not stopped else bounded

        options = self._settings(session)
        lease = session._turn_lease()
        carrying = set() if lease is None else {lease.token}
        token = _CARRYING_OUT.set(_CARRYING_OUT.get() | carrying)
        try:
            return session.lock(
                resolve,
                options.get("lock_ttl", _RESOLUTION_LOCK_SECONDS),
                options.get("lock_wait", _RESOLUTION_WAIT_SECONDS),
            )
        finally:
            _CARRYING_OUT.reset(token)

    def _tell(
        self,
        kind: type[ToolApproved | ToolDenied | ToolApprovalExpired],
        session: Session,
        run_id: str,
        call: ToolCallInput,
        tool: HarnessTool | None,
        decided_by: str,
    ) -> None:
        """The event of what became of a waiting call. One whose stored arguments
        cannot be digested is told of with none."""
        known = call if _digestible(call.arguments) else replace(call, arguments={})
        self._tool_decision(kind, session, run_id, known, tool, decided_by)

    @as_scope
    def _as_the_run_that_asked(
        self,
        session: Session,
        mode: AgentMode,
        run: RunContext,
        run_id: str,
        stored: Sequence[Mapping[str, Any]],
        read: Sequence[ThreadMessage],
    ) -> Generator[None, None, None]:
        """What runs in here spends from the budget of the paused run: the steps it
        had left, its run tree and its plan's shared budget, held and settled as a
        turn without a message does. The turn with the new message keeps its own, and
        a cancel of either is one of both. The borrowed budget has no time limit.

        A turn that already holds the plan's shared budget, as one of the plan's own
        steps does, takes no second hold of it: what runs in here spends from that
        turn, and takes no more steps than the paused run had left."""
        paused = paused_approval_row(stored)
        if paused is None:
            yield
            return
        asker, ttl = str(uuid.uuid4()), self.lock_ttl(session)
        member = self._trees.membership_of(session, asker, None, "")
        held = self._plans.ledger_of(run_id) is not None
        if held:
            asking = replace(run, depth=member["depth"])
        else:
            asking = self._bounded_run(session, RunContext.root(run_id, RunBudget(mode.max_steps)))
            asking = replace(asking, depth=member["depth"], binding=run.binding)
            # What a call reads as the running turn is this one: a cancel through it
            # stops the turn, before the next call and before the next model step.
            asking.ledger._cancelled_with(run.ledger)
            if asking.agent is not None and "harness_agent_spend" in paused:
                asking.ledger.carry_agent_spend(
                    asking.agent, *carried_agent_spend(paused["harness_agent_spend"])
                )
        self._trees.record(session, asker, member, asking)
        try:
            facts, forged = self._allowance_facts(
                session, mode, "none", None, "", stored, None, read
            )
            first = _allowance(facts, forged)
            if not held:
                asking.ledger.record_steps(first["used"])
            begin_steps = asking.ledger.steps
            asking, tree_left = self._trees.root_run(
                session, asker, asking, member, ttl, first["own_left"]
            )
            left = first["own_left"] if tree_left is None else min(first["own_left"], tree_left)
            plan_left: int | None
            if held:
                self._plans.spends_with(asker, run_id)
                plan_left = max(0, run.budget.max_steps - begin_steps)
            else:
                asking, plan_left = self._plans.plan_turn(
                    session, asker, asking, None, ttl, "", "none", left
                )
            facts = {**facts, "tree_left": tree_left, "plan_left": plan_left}
            allowed = _allowance(facts, forged)
            asking = replace(
                asking,
                budget=replace(asking.budget, max_steps=begin_steps + allowed["allowance"]),
            )
            self._trees.allot(
                asker, {**allowed, "facts": facts, "forged": forged}, begin_steps, asking.budget
            )
            token = _TURN_RUN.set((session.key(), asking, asker))
            try:
                yield
            finally:
                _TURN_RUN.reset(token)
        finally:
            self._plans.settle_run(session, asker)
            self._trees.finished(session, asker)

    def _end_calls_of_a_stopped_plan(self, session: Session) -> None:
        """Store what the waiting calls of the newest step read, when the plan they
        were asked for was cancelled: they never start. A call that started, or
        that a person refused, keeps what is true of it. Where this cannot be
        stored, the next turn does it before it reads the conversation."""
        ended: list[ToolCallInput] = []

        def outcomes(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
            ended.clear()
            work = self._unresolved(entries, mode)
            if work is None:
                return []
            calls, _, decisions, approval_ids, _, _, repeated, step = work
            asking = next(entry for entry in entries if entry.position == step)
            said = plan_stopped(session.plan_store(), asking)
            if said is None or repeated:
                return []
            for row, approval_id in zip(calls, approval_ids, strict=True):
                decision = decisions.get(approval_id) if approval_id is not None else None
                if approval_id is not None and (decision is None or decision["approved"]):
                    ended.append(_stored_call(row))
            if not ended:
                return []
            results = [tool_result_entry(call, said) for call in ended]
            return [{**tool_result_row(results), ANSWERS_STEP: {"position": step}}]

        try:
            with outside_any_start():
                mode = self._modes.for_agent(session.agent).resolve(session.mode())
                run = session.run()
                run_id = run["id"] if run else ""
                session.thread()._append(outcomes, run_id or None, _BY_HARNESS)
            for call in ended:
                self._tell(ToolDenied, session, run_id, call, None, "policy")
        except Exception as problem:  # noqa: BLE001 - the plan is cancelled either way
            logging.getLogger(__name__).warning(
                "The calls of a cancelled plan are ended by the next turn: %s.",
                class_label(problem),
            )

    def _plan_steps_for(
        self, session: Session, prompt: str, context: RunContext | None
    ) -> list[dict[str, str]]:
        """The plan steps the turn that begins works for: the one advance() claimed
        for it, those its paused questions were asked for when it brings no new
        message, and those of the turn that starts this subagent. A turn on a
        subagent that the runner did not start works for the steps the subagent
        was started for while their plan is live. An ordinary turn works for none,
        and so does one that begins after the plan was cancelled: what it asks is
        asked with that known."""
        if self._trees.context_kind(context) == "runner":
            return works_for()
        store = session.plan_store()
        steps = claimed_steps(session.key())
        if prompt == "":
            steps += standing_steps(store, resumed_steps(session.thread().rows()))
        if self._plans.enabled():
            steps += live_steps(store, session.child_plan_steps())
        return [step for place, step in enumerate(steps) if step not in steps[:place]]

    @staticmethod
    def _replaced(
        messages: list[ThreadMessage], mode: AgentMode
    ) -> list[tuple[int, list[tuple[dict[str, Any], str]]]]:
        """The gated calls of earlier steps a later step replaced, with no result yet."""
        return replaced_steps(messages, mode.needs_approval)

    @staticmethod
    def _unresolved(messages: list[ThreadMessage], mode: AgentMode) -> _Unresolved | None:
        """The gated calls of the last tool-calling turn that have no result
        yet, each with the approval id of its OWN request (or None), and
        whether the turn repeats a call id. See :data:`_Unresolved`."""
        rows = [entry.message for entry in messages]
        view = thread_view(rows, messages)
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

        # A superseded step is answered by the replaced-step denials, never
        # resolved.
        if last_step_superseded(messages):
            return None

        assistant = view[index]
        # Decisions from every tool result row after the turn, and results
        # from the turn's whole segment. Each result is paired with its own call by
        # position, so every call keeps its own outcome, gated or not, also when
        # calls share an id.
        _, decisions = step_answers(rows, messages)
        results = last_step_results(messages)
        # Each request is paired with its own call by position, so a request
        # answers only the call it was issued for, also when calls share an id.
        # Only the requests this step asked FIRST: a later row repeating an
        # approval id (a copy of the paused step) asks for nothing.
        own = own_approvals(messages)
        requested = {
            index: approval_id
            for index, approval_id in asked_calls(assistant, results).items()
            if approval_id in own
        }

        # A call that has a result is DONE, whatever its decision says. A call that
        # needs nobody is not this method's to run. A call the harness recorded
        # as started may have run: it is not started here, and gets no stored
        # outcome here; the replay answers it "interrupted" until its own result
        # lands.
        step = step_position(messages)
        started = started_calls(messages)
        # A call whose approval an earlier version recorded with no record of its
        # start, and a call of a tool taking no approval in a step the harness
        # ran, may have run: neither gets a stored outcome here.
        closed = calls_that_may_have_run(messages)
        stored_step = next(entry for entry in messages if entry.position == step)
        waiting = [
            index
            for index, row in enumerate(assistant["tool_calls"])
            if index not in results
            and (step, row["id"], row["name"]) not in started
            and (step, index) not in closed
        ]
        # The harness asks about each call that needs a person and runs the others at
        # once. Only with a question under another id for each call of the step that has
        # none, also one that is done, was a person asked about each, and none ran
        # without a yes.
        unasked = len(assistant["tool_calls"]) - len(requested)
        ran = ran_without_asking(stored_step, assistant) and not (
            stored_step.harness
            and (
                questions_that_name_no_call(assistant, own) == unasked
                or (lost_its_question(stored_step, assistant) and not decisions)
            )
        )
        copies = {} if stored_step.harness else copies_of_waiting_calls(messages)
        pending = [
            (assistant["tool_calls"][index], requested.get(index))
            for index in waiting
            if index in requested
            or (step, call_told(assistant["tool_calls"][index])) in copies
            or (not ran and mode.needs_approval(assistant["tool_calls"][index]["name"]))
        ]

        if not pending:
            return None

        return (
            [row for row, _ in pending],
            repeatable_results(stored_step.message, [results[i] for i in sorted(results)]),
            decisions,
            [approval_id for _, approval_id in pending],
            approval_tool_scope(rows, messages),
            ambiguous_calls(
                assistant,
                next(row.message for row in messages if row.position == step).get(
                    "additional_content"
                ),
            ),
            repeats_call_ids(assistant),
            step,
        )

    @classmethod
    def _start_and_run(
        cls,
        live: Session,
        offered: Sequence[HarnessTool],
        call: ToolCallInput,
        approval_id: str | None,
        step: int,
        run_id: str,
        run: RunContext,
        mode_refuses: Callable[[], str | None],
        tells: Callable[[], None],
    ) -> tuple[dict[str, Any], bool, bool, str]:
        """Record that the approved call is starting, then run it, and say whether
        it was invoked, whether the start was recorded here, and who refused a
        call that did not start. ``tells`` is called between the two.

        The decision that STANDS for its approval is read again at this
        moment: a denial recorded since the resume read its history refuses
        the call, and so does a message that replaced the step. The write-ahead row comes first, so a call whose result the
        store then fails to record reads interrupted, and a later turn that reads
        this row does not start it.

        The call policy is asked before that, outside the store's lock. An error
        of it ends the run: nothing is stored for the call, and its approval stays.
        The mode is read again after it, in the step that stores the start.

        A call that does not run is recorded rather than raised. Resolution runs
        at the start of every send(), so a call that raises here, because its
        tool is no longer offered to this run, would raise again on every later
        send(), and the session could never move on. The approval stands, but the
        call does not run.
        """
        if not any(candidate.name == call.name for candidate in offered):
            return tool_result_entry(call, _not_available(call.name)), False, False, "policy"
        refusal, by, arguments = NOT_OPEN, "policy", _for_the_tool(call)
        tool, allowed = (None, None) if arguments is None else _ask_the_policy(offered, call)
        steps: list[dict[str, str]] = []

        def start(messages: list[ThreadMessage]) -> dict[str, Any] | None:
            nonlocal refusal, by, steps
            if run.ledger._stopped(run.budget):
                raise _RunStopped
            if (step, call.id, call.name) in started_calls(messages) or not is_open(
                messages, step, approval_id
            ):
                # Another worker started or answered it since this one read the
                # history. Its own result is its outcome; nothing is stored here.
                refusal = INTERRUPTED
                return None
            _, standing = step_answers([entry.message for entry in messages], messages)
            if said := unclear_answers(messages, step, standing).get(call.id):
                # Something stored since makes it unclear whether the call may run.
                refusal = said
                return None
            now = standing.get(approval_id, {}) if approval_id is not None else {}
            at = next(i for i, entry in enumerate(messages) if entry.position == step)
            replaced: str | None = None
            if superseded_at(messages, at) != -1:
                # The conversation went on since: the call reads what replaced_steps says.
                replaced = REPLACED_BY_LATER_STEP if messages[at].harness else INTERRUPTED
            if approval_id is None or now.get("approved") is not True:
                if not now and approval_id is not None and replaced is not None:
                    # Behind a later step with tool calls only that step's answers were read.
                    # A no to this call, stored before it, is still what the model reads.
                    # One stored before this call's own step is about an earlier question.
                    refusal = replaced
                    since = [entry for entry in messages if entry.position > step]
                    now = _standing_decisions(since).get(approval_id, {})
                if now and now["approved"] is not True:
                    # A person said no since: the model reads that, as for any no.
                    refusal, by = now["reason"] or "User denied tool execution", "person"
                return None
            if replaced is not None:
                refusal = replaced
                return None
            if messages[at].harness and not _is_the_asked_call(
                messages[at].message, approval_id, call
            ):
                refusal = NOT_THE_APPROVED_CALL
                return None
            if said := mode_refuses():
                refusal = said
                return None
            if arguments is None or allowed is None:
                refusal = _not_copied(call.name)
                return None
            if not allowed:
                refusal = f"Not run: this call to {call.name} is not authorized."
                return None
            # Last, so that a plan cancelled before this start is stored stops the call.
            if said := plan_stopped(live.plan_store(), messages[at]):
                refusal = said
                return None
            steps = plan_steps_of(messages[at])
            return started_row(call.id, call.name, approval_id, step)

        recorded = cls._start_call(live.thread(), start, run_id)
        if not recorded or arguments is None or tool is None:
            return tool_result_entry(call, refusal), False, False, by
        tells()
        # A subagent it starts works for the plan steps this call was asked for.
        with working_for(steps):
            return (*cls._run_approved(tool, call, arguments), True, "person")

    @staticmethod
    def _start_call(
        thread: Thread,
        start: Callable[[list[ThreadMessage]], dict[str, Any] | None],
        run_id: str,
    ) -> bool:
        """Store the start of an approved call, or nothing, and say which."""
        return thread._record_start(start, run_id)

    @classmethod
    def _run_approved(
        cls, tool: HarnessTool, call: ToolCallInput, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Run a call a person approved, whose start is stored, and say it was invoked."""
        try:
            return cls._invoke(tool, call, arguments), True
        except HarnessError as error:
            # The policy was asked before the start, so this is the tool's own error.
            return tool_result_entry(
                call, what_a_tool_said(f"The tool failed: {_text_of(error)}")
            ), True

    @staticmethod
    def _invoke(
        tool: HarnessTool, call: ToolCallInput, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            renew_turn_leases()  # before each tool
            result = tool.handle(arguments)
        except HarnessError as error:
            # A refused call propagates. A refusal fed back to the model reads
            # as a retryable failure, which is the opposite of a guard.
            if harness_code(error) == "call_not_authorized":
                raise

            return tool_result_entry(call, what_a_tool_said(f"The tool failed: {_text_of(error)}"))
        except Exception as error:  # noqa: BLE001 - a tool is someone else's code
            # A failed tool is a RESULT, not a crashed run: the model can often
            # recover, and losing the whole turn to one bad call is worse.
            return tool_result_entry(call, what_a_tool_said(f"The tool failed: {_text_of(error)}"))

        # Copied once to the plain data a store keeps: only the copy is recorded.
        try:
            stored = stored_form(result)
            if not agrees(result, stored):
                refused = str(HarnessError.inconsistent_host_value(TOOL_RESULT))
                return tool_result_entry(call, refused)
            text = stored if isinstance(stored, str) else json.dumps(stored)
            return tool_result_entry(call, what_a_tool_said(text))
        except Exception:  # noqa: BLE001 - what a tool returns is someone else's object
            # The tool ran, so the run goes on and the model is told so. The
            # error is not shown: it can quote what the tool returned.
            return tool_result_entry(call, UNWRITABLE_RESULT)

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
        session.complete_run(run_id, finish_reason, called)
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
        told = FAILURES_TOLD.get()
        if told is not None and isinstance(event, RunFailed):
            told.add(event.session_key)
        if self._events is not None:
            self._events.emit(event)


#: What :meth:`AgentRuntime._unresolved` finds: the open calls, the results
#: the step has, the decisions, each open call's approval id, the tool scope,
#: the ambiguous call ids, whether the step repeats an id, and the step's
#: position in the thread.
_Unresolved = tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[str | None],
    tuple[list[str], bool] | None,
    set[str],
    bool,
    int,
]


def _user_row(prompt: str, attachments: Sequence[object]) -> dict[str, Any]:
    """A turn's message as the thread keeps it. With attachments, the shape
    prism-ai-core's UserMessage.to_dict() writes: the media parts, then the
    turn's own text as a trailing text part, which from_dict() strips back off."""
    if not attachments:
        return {"type": "user", "content": prompt}
    return {
        "type": "user",
        "content": prompt,
        "additional_content": [*attachments, {"text": prompt}],
        "additional_attributes": {},
    }


def _at_position(
    rows: Sequence[Mapping[str, Any]], positions: Sequence[int], position: int
) -> int | None:
    """The index in ``rows`` of the step at thread ``position`` (``positions``
    the rows' stored positions, index for index), or None."""
    for index, stored in enumerate(positions):
        if stored == position and index < len(rows):
            return index if step_calls(rows[index]) else None
    return None


def _row_at(
    rows: Sequence[dict[str, Any]], held: Sequence[ThreadMessage], position: int
) -> list[dict[str, Any]]:
    """The row at thread ``position``, alone, as every reader takes it."""
    return [row for row, entry in zip(rows, held, strict=True) if entry.position == position]


def _same_name(one: ToolCallInput, other: ToolCallInput) -> bool:
    return (one.id, one.name) == (other.id, other.name)


def _outcomes_at_an_error(
    entries: list[ThreadMessage],
    results: list[dict[str, Any]],
    failed: ToolCallInput | None,
    starts: int | None,
    behind: list[dict[str, Any]],
    position: int,
) -> list[dict[str, Any]]:
    """The row a step's calls get when one of them ends the run with an error.

    ``failed`` is that call where its tool was not invoked. It reads that it did not
    start only where the stored rows show no start of it: a write that raised may
    have been stored, and the call then keeps the start without a result. ``starts``:
    how many calls told as it is this run started before it; None where its own start
    was not tried."""
    # Read without the starts, which name a call by id and tool only. A call that got a
    # result meanwhile keeps that one.
    still_open = open_calls([e for e in entries if e.message.get(STARTED_KEY) is None], position)
    told = list(results)
    if failed is not None and (
        starts is None or sum(_starts(entry, position, failed) for entry in entries) == starts
    ):
        told.append(tool_result_entry(failed, NOT_STARTED_RESULT))
    told += [e for e in behind if (e["tool_call_id"], e["tool_name"], None) in still_open]
    return [{**tool_result_row(told), ANSWERS_STEP: {"position": position}}] if told else []


def _approved_waiting(entries: list[ThreadMessage]) -> bool:
    """Whether a call of the last step has a person's yes and has not started."""
    position = step_position(entries)
    if not position or last_step_superseded(entries):
        return False
    _, decisions = step_answers([entry.message for entry in entries], entries)
    return any(
        approval_id is not None and decisions.get(approval_id, {}).get("approved") is True
        for _, _, approval_id in open_calls(entries, position)
    )


#: The one outcome of an open call of a resumed step whose tool the mode
#: lists but nothing supplies (G-387 round 18, G-472 E2; the reference's
#: text): it could never have run, and it never will.
NOT_OFFERED_RESULT = "Tool call was not run because its tool is not offered"

#: The one outcome of an approved call on a step parked with no offer record
#: the harness can verify, closed by a denial of another of its calls.
UNVERIFIABLE_RESULT = (
    "Tool call was not run because its step has no offer record the harness can verify"
)


def _only_deniable(row: list[dict[str, Any]]) -> bool:
    """Whether the waiting step (its row alone) can only be denied: its record
    of what was supplied when it was stored cannot be read, or contradicts the
    names recorded beside it. A step without a record is not one of these."""
    if unsupplied_at_park(row) == EVERY_CALL_UNSUPPLIED:
        return True
    names = row[0].get("harness_tool_names") if row else None
    return isinstance(names, list) and park_record_contradicts(
        row, [name for name in names if isinstance(name, str)]
    )


def _not_supplied(row: list[dict[str, Any]], call_id: str) -> bool:
    """Whether nothing supplied the tool of this call when the waiting step (its
    row alone) was stored. An id several calls share names them all."""
    parked = unsupplied_at_park(row)
    if parked == EVERY_CALL_UNSUPPLIED:
        return True
    return isinstance(parked, list) and any(call_id == named for named, _ in parked)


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


def _plain_response(
    response: LlmResponse,
) -> tuple[LlmResponse, dict[int, dict[str, Any] | None]]:
    """``response`` with each tool call copied once to plain data, as a store
    keeps it: arguments no store can hold, or that are no map of named values as
    they were sent, are the unusable marker (the call asks nobody and runs
    nothing). Beside it, by the ``id()`` of each of those calls, a copy of its
    arguments as they were sent, a tuple still a tuple, or None when a value
    cannot be copied."""
    if not response.tool_calls:
        return response, {}
    calls: list[LlmToolCall] = []
    copies: dict[int, dict[str, Any] | None] = {}
    for call in response.tool_calls:
        try:
            arguments = stored_form(call.arguments)
        except (TypeError, ValueError, RecursionError):
            arguments = UNUSABLE_ARGUMENTS_RECORD
        else:
            if not agrees(call.arguments, arguments):
                raise HarnessError.inconsistent_host_value(TOOL_CALL)
        named = usable_arguments(call.arguments)
        if named is None:
            arguments = UNUSABLE_ARGUMENTS_RECORD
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
        copies[id(calls[-1])] = None if named is None else _copied(named)
    return replace(response, tool_calls=calls), copies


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


def _awaiting(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the session waits on a person's approval a resume would act
    on: one still undecided, or one decided whose call has no result yet
    (G-387 round 10)."""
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
    propagates, so the start it decides fails closed (G-387). One that a plan
    asked for which was cancelled or replaced is not answerable either: no yes
    starts its call."""
    if _unanswerable(session, rows) is not None:
        return False
    waiting = paused_approval_row(rows)
    return waiting is None or plan_stopped_in(session.plan_store(), waiting) is None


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
        decided_awaiting_resume=response.decided_awaiting_resume,
        structured=document,
    )


def _offered(offered: Sequence[HarnessTool], name: str) -> HarnessTool | None:
    return next((tool for tool in offered if tool.name == name), None)


def record_approval(
    session: Session, approval_id: str, approved: bool, reason: str | None = None
) -> None:
    """Answer a pending approval, durably.

    The decision is RECORDED IN THE THREAD, not held anywhere else. Who may
    approve is the APPLICATION's decision, not this package's: the session is
    already scoped to a participant, so nobody can answer another participant's
    approval through it, but "this user may approve THIS action" is a question
    only the host can answer. Authorize before calling.

    Nothing runs until the next ``send()``, which acts on every decision recorded
    by then and refuses any pending call still without one. With several
    pending, record them all first: an approve given after that is refused with
    ``approval_not_pending`` and records nothing.

    ``approval_id`` is :attr:`PendingApproval.id`, not the tool call id. A
    decision for an id that was never asked is refused with
    ``approval_not_pending`` and not recorded. A deny whose id differs from the asked one
    only by spaces or invisible characters at its ends, or is written as another form of
    the same number, counts for that question.

    ``approved`` must be a ``bool`` and ``reason`` a string or None: any other value,
    also ``1`` or ``"yes"``, raises ``TypeError``. An ``approval_id`` that is no text
    was never asked: it is refused with ``approval_not_pending``. A subclass of ``str``
    as the id, or a reason that reads otherwise than it is stored, is refused with
    ``inconsistent_host_value``. Nothing is recorded then.

    ANY DENY IS FINAL. Approving an approval that already has a deny is refused
    with ``approval_not_pending`` and records nothing. A deny sent again records
    nothing, and nor does an approve for one already approved; a deny after an
    approve is recorded and revokes it. Once the approved call has started or has
    its own result, a deny is refused with ``approval_not_pending`` and records
    nothing: it comes too late to stop the call.

    An approve recorded by an earlier version runs the call only in a step that
    0.5.4 stored. In any other step the call may have run already and does not
    run. Approving it again there is refused with
    ``approval_not_pending`` and records nothing. Deny it with a reason instead.
    """

    if type(approved) is not bool:
        raise TypeError("approved must be a bool")
    if reason is not None and not isinstance(reason, str):
        raise TypeError("reason must be a string or None")
    if not isinstance(approval_id, str):
        # Its type only: what such a value says about itself is not repeated.
        raise HarnessError.approval_not_asked(type(approval_id).__name__)
    approval_id = exact_text(approval_id, DECISION)
    reason = None if reason is None else checked_form(reason, DECISION)

    def decision(entries: list[ThreadMessage]) -> dict[str, Any] | None:
        taken: list[str] = []
        refusal: HarnessError | None = None
        for each in [approval_id] if approved else refused_questions(entries, approval_id):
            try:
                if takes_decision(entries, each, approved):
                    taken.append(each)
            except HarnessError as error:
                refusal = error
        if refusal is not None and not taken:
            raise refusal
        asker = _asking_steps(entries).get(approval_id) if approved else None
        if (
            asker is not None
            and not _has_started(entries, approval_id)
            and plan_stopped(session.plan_store(), asker) is not None
        ):
            # Its plan was cancelled or replaced, so this yes would start nothing.
            raise HarnessError.approval_of_a_stopped_plan(approval_id)
        if taken:
            # A decision the resuming turn could not act on at all is refused
            # too: a child with no saved binding, or one too deep to run.
            assert_decidable(session, _without_copied_rows(_as_read(entries)[0]))
        given = [{"approval_id": each, "approved": approved, "reason": reason} for each in taken]
        return tool_result_row([], given) if given else None

    with outside_any_start():
        run = session.run()
    # A decision is never a runner start's own run: it reads the child's
    # records as any other reader does, even from inside one.
    with outside_any_start():
        session.thread()._record_decision(decision, run["id"] if run else None)


def _of_the_serving_model(
    received: list[LlmToolCall], content: dict[str, Any], finish_reason: str
) -> tuple[list[LlmToolCall], dict[str, Any]]:
    """A reply's calls and content without the calls of a model that declined the
    turn (an Anthropic ``fallback``): such a call never runs and is not stored.

    :raises HarnessError: ``unreplayable_stored_content`` where the content does
        not say which model made a call. A reply that ended its turn waits for no
        tool, so where its content holds no call at all, its calls are left out.
    """
    declined, unplaced = calls_of_a_switched_reply(
        content,
        [{"id": call.id, "name": call.name, "arguments": call.arguments} for call in received],
    )
    if unplaced:
        stop = content.get("stop_reason")
        ended = (
            stop == "end_turn"
            if isinstance(stop, str)
            else str(finish_reason).lower() in ("stop", "end_turn")
        )
        blocks = content["content_blocks"]
        if not ended or any(isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks):
            raise HarnessError.calls_of_two_models()
        return [], content
    if not declined:
        return received, content
    kept = [call for place, call in enumerate(received) if place not in declined]
    return kept, without_declined_blocks(content)


_RUN_STOPPED = (
    "Not run: this run was stopped before this call was started. "
    "Call the tool again if it is still needed."
)


#: A call the host's tool policy allowed when the step began, and no longer does.
_POLICY_REVOKED = "Not run: this call needs approval, and the tool policy no longer allows it."


def _not_available(name: str) -> str:
    return f"Not run: {name} is not available to this run."


def _needs_a_person(name: str) -> str:
    return (
        f"Not run: {name} now needs a person's approval. Call the tool again if it is still "
        "needed, and the person will be asked."
    )


def _takes_no_approval(mode: AgentMode, name: str) -> bool:
    """Whether ``mode`` offers the tool ``name`` and asks no approval for it."""
    return ("*" in mode.tools or name in mode.tools) and not mode.needs_approval(name)


def _stored_call(row: Mapping[str, Any]) -> ToolCallInput:
    """A call of a stored step, as the readers give it."""
    return ToolCallInput(
        id=row["id"], name=row["name"], arguments=row["arguments"], result_id=row["result_id"]
    )


def _starts(entry: ThreadMessage, position: int, call: ToolCallInput) -> bool:
    """Whether ``entry`` is the harness's record that a call told as this one, of
    the step at ``position``, started."""
    started, mark = entry.message.get(STARTED_KEY), entry.message.get(ANSWERS_STEP)
    return (
        entry.harness
        and isinstance(started, dict)
        and isinstance(mark, dict)
        and mark.get("position") == position
        and (started.get("tool_call_id"), started.get("tool_name")) == (call.id, call.name)
    )


def _is_the_asked_call(
    step: Mapping[str, Any], approval_id: str | None, call: ToolCallInput
) -> bool:
    """Whether the question under ``approval_id`` in the stored ``step`` is about
    this call: the tool's name and the arguments the person was shown, as stored
    and as they are about to run. One stored before a question named them is."""
    calls = [
        one
        for one in step.get("tool_calls") or ()
        if isinstance(one, dict) and one.get("id") == call.id and one.get("name") == call.name
    ]
    return all(
        any(binds(request, one, call.arguments) for one in calls)
        for request in step.get("tool_approval_requests") or ()
        if isinstance(request, dict)
        and request.get("approval_id") == approval_id
        and CALL_BINDING in request
    )


def _ask_the_policy(
    offered: Sequence[HarnessTool], call: ToolCallInput, known: bool | None = None
) -> tuple[HarnessTool | None, bool | None]:
    """The tool to run this call with, which does not ask again, and whether each
    call policy around it allows the call. What one raises goes to the application.
    Each gets a copy of the arguments: what it changes there reaches nobody else.
    None when a copy cannot be made."""
    tool = next((candidate for candidate in offered if candidate.name == call.name), None)
    # ``known``: what the policy said when it was asked before, with these arguments.
    if known is not None and type(tool) is AuthorizedTool:
        return tool._tool, known
    # A wrapper class with a handle() of its own asks in its own way, when it runs.
    while (
        isinstance(tool, AuthorizedTool)
        and getattr(tool.handle, "__func__", None) is AuthorizedTool.handle
    ):
        arguments = _for_the_tool(call)
        if arguments is None:
            return tool, None
        tool, allowed = tool.asked(arguments)
        if not allowed:
            return tool, False
    return tool, True


def _for_the_tool(call: ToolCallInput) -> dict[str, Any] | None:
    """A copy of the call's arguments, lists and objects inside them too: a tool
    that changes what it was given must not change what is stored with its result.
    Made before the call starts. None when a value cannot be copied."""
    return _copied(call.arguments)


def _copied(arguments: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        return deepcopy(dict(arguments))
    except Exception:  # noqa: BLE001 - a value of the application's client
        return None


def _not_copied(tool: str) -> str:
    return f"Not run: the arguments for {tool} could not be copied."


def _approval_expired(tool: str) -> str:
    return (
        f"Not run: the approval for {tool} has expired. "
        "Call the tool again if it is still needed, and the person will be asked to approve it again."
    )


def _with_an_id(call: LlmToolCall) -> LlmToolCall:
    """The call as the client gave it. An id that is a number, true or false reads as its
    JSON text, and a null id or name as an empty one."""
    call_id = json.dumps(call.id) if isinstance(call.id, (int, float)) else call.id
    if call_id is call.id and call_id is not None and call.name is not None:
        return call
    return LlmToolCall(
        id="" if call_id is None else call_id,
        name="" if call.name is None else call.name,
        arguments=call.arguments,
        result_id=call.result_id,
        reasoning_id=call.reasoning_id,
        reasoning_summary=call.reasoning_summary,
    )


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


def _replay(messages: Sequence[ThreadMessage]) -> list[dict[str, Any]]:
    """The thread as the model is shown it, with what was stored beside each row."""
    return replay_view(messages)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
