"""The loop: prompt in, turns out, everything recorded."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from typing import Any, TypedDict

from prism_harness.address import validate_agent
from prism_harness.arguments_digest import args_digest
from prism_harness.attachments import admit_attachments
from prism_harness.blank_text import is_empty
from prism_harness.errors import HarnessError, _name_the_started_calls
from prism_harness.events import (
    HarnessEvents,
    RunFailed,
    RunFinished,
    RunStarted,
    ToolApprovalExpired,
)
from prism_harness.modes import AgentMode, ModeRegistry
from prism_harness.session import Session
from prism_harness.structured import schema_name, schema_problems
from prism_harness.subagents import RunBudget, RunContext
from prism_harness.thread import _HARNESS_RECORDING, ThreadMessage
from prism_harness.thread_rows import (
    ANSWERS_STEP,
    ARGUMENTS_AS_SENT,
    INTERRUPTED,
    NOT_OPEN,
    REPEATED_CALL_ID,
    REPLACED_BY_LATER_STEP,
    REPLACED_STEP,
    UNWRITABLE_RESULT,
    ToolCallInput,
    _standing_decisions,
    ambiguous_calls,
    approval_run_steps,
    approval_tool_scope,
    approved_before_starts,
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
from prism_harness.tools import AuthorizedTool, HarnessTool, ToolAuthorizer, ToolRegistry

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
    #: Set when the tree ran out of budget, or was cancelled.
    stopped_because: str | None = None


@dataclass(frozen=True)
class StructuredAgentResponse(AgentResponse):
    """One structured run's result: the document, and the text it was read from.

    BOTH, not one. ``structured`` is what the caller asked for, and ``text`` is
    what the model actually sent -- which is also exactly what the thread stored,
    so a transcript and a parse can be compared rather than trusted.
    """

    #: Checked against the schema before it got here; a run that could not
    #: produce one raised. None when the run stopped before the model answered
    #: (``awaiting_approval``, ``budget_exhausted``): see ``finish_reason``.
    structured: Any = None


#: How long resolving approvals may hold the session lock: long enough for a tool to run.
_RESOLUTION_LOCK_SECONDS = 300

#: How long a second worker waits for that lock before giving up without running anything.
_RESOLUTION_WAIT_SECONDS = 30


class RuntimeConfig(TypedDict, total=False):
    provider: str | None
    model: str | None
    max_steps_ceiling: int | None
    max_output_tokens_per_call: int | None
    lock_ttl: int
    lock_wait: int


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

    def _settings(self, session: Session) -> RuntimeConfig:
        return {
            **self._config,
            **(self._agents.get(session.agent, {}) if session.agent is not None else {}),
        }

    def _bounded_run(self, session: Session, run: RunContext) -> RunContext:
        options, budget = self._settings(session), run.budget
        steps, output = options.get("max_steps_ceiling"), options.get("max_output_tokens_per_call")
        if steps is None and output is None:
            return run
        return RunContext(
            run.ledger,
            RunBudget(
                budget.max_steps
                if steps is None
                else min(budget.max_steps, run.ledger.steps + steps),
                budget.max_cost_usd,
                budget.max_seconds,
                budget.max_output_tokens_per_call
                if output is None
                else min(budget.max_output_tokens_per_call or output, output),
            ),
            run.parent_run_id,
            run.depth,
        )

    def effective_tools(
        self, session: Session, mode_name: str | None = None
    ) -> list[dict[str, str]]:
        session._cached_state = None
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

        A RUN THAT STOPS BEFORE THE ANSWER is not a failure: one waiting for a
        person, or out of steps, returns with ``structured`` None, and its
        ``finish_reason``, ``pending_approvals`` and ``stopped_because`` as
        :meth:`send` returns them. Resume it with ``send_structured`` again.

        :raises HarnessError: ``structured_unreadable`` or
            ``structured_schema_violation``.
        """
        response = self._turn(session, prompt, tool_names, context, additional_content, schema)

        if isinstance(response, StructuredAgentResponse):
            return response

        # The run stopped before the model answered: for a person, or out of
        # steps. There is no document yet, so ``structured`` is None and the
        # stop fields say why.
        return StructuredAgentResponse(
            run_id=response.run_id,
            text=response.text,
            steps=response.steps,
            tool_calls=response.tool_calls,
            finish_reason=response.finish_reason,
            pending_approvals=response.pending_approvals,
            stopped_because=response.stopped_because,
            structured=None,
        )

    def _turn(
        self,
        session: Session,
        prompt: str,
        tool_names: Sequence[str] | None = None,
        context: RunContext | None = None,
        additional_content: Sequence[object] = (),
        schema: dict[str, Any] | None = None,
    ) -> AgentResponse:
        # Refused before a run exists: a bad attachment is a mistake in the call,
        # and it should not cost a run, events or budget.
        attachments = admit_attachments(prompt, additional_content)
        # The application may keep one session object over several turns. What it
        # read in an earlier one is dropped: another worker may have switched or
        # forgotten the mode, the model or the provider since.
        session._cached_state = None
        session._keep_stored_mode()
        mode = self._modes.for_agent(session.agent).resolve(session.mode())
        options = self._settings(session)
        provider = session.provider() or options.get("provider") or "unknown"
        model = session.model() or options.get("model") or "unknown"
        run_id = str(uuid.uuid4())
        run = self._bounded_run(
            session, context or RunContext.root(run_id, RunBudget(mode.max_steps))
        )
        thread = session.thread()

        if run.too_deep():
            raise HarnessError.run_not_permitted(
                f"This run is nested {run.depth} deep, at or past the ceiling. Nobody debugs a "
                "tree that deep, and a configuration that produced one is a mistake worth "
                "reporting rather than executing."
            )

        session.begin_run(run_id, mode.name, provider, model)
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
            )
        )

        called: list[str] = []
        # Each call whose tool was entered, or whose start is stored.
        started: list[ToolCallInput] = []
        try:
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
            messages = thread._entries()
            stored = [entry.message for entry in messages]
            scope = approval_tool_scope(stored, messages)
            # A resume continues the paused run's step count; it never opens a
            # new allowance. Only for a root run: a child's steps are already on
            # the tree ledger its caller hands back in.
            if prompt == "" and context is None:
                run.ledger.record_steps(approval_run_steps(stored, messages) or 0)
            if scope is not None:
                names, legacy = scope
                if legacy:
                    logging.getLogger(__name__).warning(
                        "Pending approval has no valid stored tool scope; offering approved requests only."
                    )
                offered = [
                    tool
                    for tool in offered
                    if tool.name in names and ("*" in mode.tools or tool.name in mode.tools)
                ]

            # Decisions recorded since the run stopped are acted on FIRST, before
            # a new prompt is recorded, so the results land after the calls they
            # answer rather than after the new turn.
            offered = self._resolve_approvals(
                session,
                mode,
                offered,
                run,
                run_id,
                called,
                started,
                scope is not None and scope[1],
                tool_names,
            )

            # A run stopped before an approved call takes no new message either:
            # stored behind the call, it would close it, and the approval stands.
            if prompt != "" and not (
                run.ledger._stopped(run.budget)
                and self._unresolved(thread._entries(), mode) is not None
            ):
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
                thread.record([turn], run_id, _HARNESS_RECORDING)

            return self._loop(
                session,
                mode,
                run,
                run_id,
                provider,
                model,
                offered,
                called,
                started,
                schema,
                tool_names,
            )
        except Exception as error:
            with suppress(Exception):
                _name_the_started_calls(error, [(call.name, call.id) for call in started])
            # THE MODEL'S OWN WORDS DO NOT BELONG IN A RUN ROW OR AN EVENT. A
            # schema violation names the values that missed, so its message
            # carries pieces of the document -- and an event carrying those would
            # put model output in every listener's telemetry, which is the same
            # reason tool arguments are names-only here. The document is already
            # in the thread, in full, where it is read deliberately rather than
            # shipped by default. An error that holds one records its CODE.
            failure = (
                error.code
                if isinstance(error, HarnessError) and error.document is not None
                else str(error)
            )
            # The error that ended the run is the one raised, whatever the store does.
            with suppress(Exception):
                session.fail_run(run_id, failure)
            self._emit(
                RunFailed(
                    run_id=run_id,
                    session_key=session.key(),
                    failure=failure,
                    steps=run.ledger.steps,
                    at=_now(),
                )
            )
            raise
        finally:
            run.ledger.record_calls(len(called))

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
    ) -> str | None:
        """What the model reads when the mode of this moment does not let an
        offered tool run: it no longer has it, or it now asks a person."""
        now = self._mode_now(session, began)
        if not any(tool.name == name for tool in self._in_mode(session, now, offered, requested)):
            return _not_available(name)
        return None if approved or not now.needs_approval(name) else _needs_a_person(name)

    def _in_mode(
        self,
        session: Session,
        mode: AgentMode,
        offered: Sequence[HarnessTool],
        requested: Sequence[str] | None,
    ) -> list[HarnessTool]:
        """Of the tools this run offers, those the mode has."""
        narrows = session.agent is not None or self._narrow_requested_tools
        if requested and not narrows:
            # The host named the tools itself, whatever the mode has.
            return list(offered)
        return [tool for tool in offered if "*" in mode.tools or tool.name in mode.tools]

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
        started: list[ToolCallInput],
        schema: dict[str, Any] | None = None,
        tool_names: Sequence[str] | None = None,
    ) -> AgentResponse:
        thread = session.thread()
        text = ""
        finish_reason = "stop"

        while True:
            # BEFORE the step, never after. Checking afterwards means the step
            # that broke the limit has already been paid for.
            exhausted = run.ledger.exhaustion(run.budget)

            if exhausted is not None:
                return self._finish(
                    session, run_id, called, "budget_exhausted", text, run, exhausted
                )

            request = LlmRequest(
                system_prompt=mode.system_prompt,
                messages=_replay(thread._entries()),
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
                    run.ledger.record_cost(None)
                raise

            run.ledger.record_steps(1)
            run.ledger.record_cost(response.cost_usd)
            text = response.text
            finish_reason = response.finish_reason

            given = [_with_an_id(call) for call in response.tool_calls or ()]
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

            # A call without a name names no tool, so no person can decide it. The
            # whole reply is refused before any of it is stored, asked or run.
            for unnamed in received:
                if is_empty(unnamed.name):
                    raise HarnessError.tool_not_available(
                        unnamed.name, [tool.name for tool in offered]
                    )

            # A client can hand back arguments it could not parse. Such a call is
            # recorded with none, asks nobody and runs nothing: the model is told.
            unusable = {call.id for call in received if usable_arguments(call.arguments) is None}
            calls = [_call_input(call) for call in received]
            failed_finish = finish_reason in ("error", "unknown")
            # Whether a person is asked is the mode's answer now, not the answer
            # it gave when the run began.
            asking = self._mode_now(session, mode) if calls and not failed_finish else mode
            # A decision names its call by id. With several calls without one,
            # nobody is asked: the calls that need a person do not run, and the
            # model reads that it can call each again.
            several = sum(is_empty(call.id) for call in calls) > 1
            gated = (
                []
                if failed_finish
                else [
                    call
                    for call in calls
                    if call.id not in unusable and asking.needs_approval(call.name)
                ]
            )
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
            # the turn's provider state, and the approvals it is waiting on.
            answering = schema is not None and not calls
            metadata = {**content, "structured": response.structured} if answering else content

            row = assistant_row(response.text, calls, metadata, requests)
            if requests:
                row["harness_tool_names"] = [tool.name for tool in offered]
            [recorded_step] = thread.record([row], run_id, _HARNESS_RECORDING)
            # Every result row the harness writes for this step names it: a
            # step recorded while a call runs never takes its results.
            answers = {ANSWERS_STEP: {"position": recorded_step.position}}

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

                return StructuredAgentResponse(
                    run_id=finished.run_id,
                    text=finished.text,
                    steps=finished.steps,
                    tool_calls=finished.tool_calls,
                    finish_reason=finished.finish_reason,
                    pending_approvals=finished.pending_approvals,
                    stopped_because=finished.stopped_because,
                    structured=response.structured,
                )

            # The calls that need nobody run now, as in the reference, and their
            # results are recorded even when the step then stops for a person.
            results: list[dict[str, Any]] = []

            again = told_again(calls)
            for place, call in enumerate(calls):
                if call in gated:
                    if several:
                        results.append(tool_result_entry(call, call_again(call.name)))
                    elif call.id in expiring:
                        results.append(tool_result_entry(call, not_for_the_application(call.name)))
                    continue

                if call.id in unusable:
                    results.append(
                        tool_result_entry(
                            call, f"Not run: the arguments for {call.name} are not a JSON object."
                        )
                    )
                    continue

                if place in again:
                    # The same call told twice: nothing tells it from two calls,
                    # so it runs once.
                    results.append(tool_result_entry(call, REPEATED_CALL_ID))
                    continue

                if run.ledger._stopped(run.budget):
                    results.append(tool_result_entry(call, _RUN_STOPPED))
                    continue

                try:
                    # Read right before the call: an earlier call of this step may
                    # have taken long enough for the mode to be switched.
                    now = self._mode_now(session, mode)
                    available = self._allowed_now(
                        session, now, self._in_mode(session, now, offered, tool_names), call.name
                    )
                    if not available and any(tool.name == call.name for tool in offered):
                        results.append(tool_result_entry(call, _not_available(call.name)))
                        continue
                    if now.needs_approval(call.name):
                        results.append(tool_result_entry(call, _needs_a_person(call.name)))
                        continue

                    arguments = _for_the_tool(call)
                    if arguments is None:
                        results.append(tool_result_entry(call, _not_copied(call.name)))
                        continue

                    called.append(call.name)
                    tool, allowed = _ask_the_policy(available, call)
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
                        session, mode, offered, tool_names, call.name, approved=False
                    ):
                        called.pop()
                        results.append(tool_result_entry(call, said))
                        continue
                    if run.ledger._stopped(run.budget):
                        called.pop()
                        results.append(tool_result_entry(call, _RUN_STOPPED))
                        continue
                    started.append(call)
                    results.append(self._invoke(tool, call, arguments))
                except Exception:
                    if results:
                        # The calls before this one are done, and their results are kept
                        # where the store takes them. This error is the one raised.
                        with suppress(Exception):
                            thread.record(
                                [{**tool_result_row(results), **answers}],
                                run_id,
                                _HARNESS_RECORDING,
                            )
                    raise

            if results:
                thread.record([{**tool_result_row(results), **answers}], run_id, _HARNESS_RECORDING)

            if requests:
                # FAILS CLOSED. The gated calls have not run, and the requests are
                # in the thread, so a different process can resume after a person
                # answers.
                return AgentResponse(
                    run_id=run_id,
                    text=text,
                    steps=run.ledger.steps,
                    tool_calls=called,
                    finish_reason="awaiting_approval",
                    pending_approvals=[
                        PendingApproval(
                            id=request["approval_id"],
                            tool=call.name,
                            arguments=dict(call.arguments),
                            tool_call_id=call.id,
                        )
                        for call, request in zip(asked, requests, strict=True)
                    ],
                )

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
        if (
            self._unresolved(session.thread()._entries(), mode) is None
            and not self._replaced(session.thread()._entries(), mode)
            and not has_open_started(session.thread()._entries())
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
            if self._replaced(live.thread()._entries(), mode):
                live.thread()._append(
                    lambda entries: [
                        {
                            **tool_result_row(
                                [
                                    tool_result_entry(
                                        ToolCallInput(
                                            id=row["id"],
                                            name=row["name"],
                                            arguments=row["arguments"],
                                            result_id=row["result_id"],
                                        ),
                                        text,
                                    )
                                    for row, text in rows
                                ]
                            ),
                            REPLACED_STEP: {"position": position},
                        }
                        for position, rows in self._replaced(entries, mode)
                    ],
                    run_id,
                    {"harness": True},
                )

            work = self._unresolved(live.thread()._entries(), mode)

            if work is None:
                # A paused step whose calls may have run runs nothing here, and
                # still bounds the tools of this run.
                rows = live.thread()._entries()
                paused = approval_tool_scope([entry.message for entry in rows], rows)
                return [tool for tool in offered if paused is None or tool.name in paused[0]]

            calls, results, decisions, approval_ids, scope, ambiguous, repeated, step = work
            # A step the application recorded: it may have run a call of a tool
            # that takes no approval in the current mode itself.
            by_application = any(
                entry.position == step and not entry.harness for entry in live.thread()._entries()
            )
            # Asked by an earlier version about several calls without an id. The
            # model may call again, unless a person refused one of them: it then reads
            # the reason, which may be about either call.
            asking = next(
                entry.message for entry in live.thread()._entries() if entry.position == step
            )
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
            earlier = approved_before_starts(live.thread()._entries())
            # Of this step only: another step's call can have the same id, or none too.
            unusable = unusable_stored_calls(
                [entry.message for entry in live.thread()._entries() if entry.position == step]
            )

            unclear = unclear_answers(live.thread()._entries(), step, decisions)
            copies = copies_of_waiting_calls(live.thread()._entries()) if by_application else {}

            def not_run(text: str) -> str:
                # The harness only knows that it did not run the call itself.
                return INTERRUPTED if by_application else text

            for row, approval_id in zip(calls, approval_ids, strict=True):
                call = ToolCallInput(
                    id=row["id"],
                    name=row["name"],
                    arguments=row["arguments"],
                    result_id=row["result_id"],
                )
                decision = decisions.get(approval_id) if approval_id is not None else None
                invoked = started = False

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
                elif decision is not None and decision["approved"] and call.id in unusable:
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
                    self._emit(
                        ToolApprovalExpired(
                            run_id=run_id,
                            session_key=live.key(),
                            tool=call.name,
                            args_digest=args_digest(call.arguments),
                        )
                    )
                    resolved.append(tool_result_entry(call, not_run(_approval_expired(call.name))))
                elif decision is not None and decision["approved"]:
                    try:
                        now = self._mode_now(live, began)
                        available = self._allowed_now(
                            live, now, self._in_mode(live, now, bounded, tool_names), call.name
                        )
                        refuses = partial(
                            self._mode_refuses,
                            live,
                            began,
                            bounded,
                            tool_names,
                            call.name,
                            approved=True,
                        )
                        entry, invoked, started = self._start_and_run(
                            live, available, call, approval_id, step, run_id, run, refuses
                        )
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
                    resolved.append(tool_result_entry(call, "No approval response provided"))
                else:
                    resolved.append(
                        tool_result_entry(call, decision["reason"] or "User denied tool execution")
                    )

                if not invoked and approval_id in earlier and decision and decision["approved"]:
                    # Its first approval was recorded by an earlier version with no
                    # record of its start, so it may have run: nothing here says it was not.
                    resolved[-1] = tool_result_entry(call, INTERRUPTED)
                began_here.append(started or invoked)

            left_out = False

            def outcomes(entries: list[ThreadMessage]) -> list[dict[str, Any]]:
                # Judged on the rows this one is written after. While a call ran,
                # another turn may have started or answered another call of the
                # step, or a person decided one nobody had: what was made here for
                # such a call is not its outcome.
                nonlocal left_out
                decided = decided_since(entries, step)
                still = [
                    call
                    for call in open_calls(entries, step)
                    if call[2] in decisions or call[2] not in decided
                ]
                made: list[tuple[dict[str, Any], bool]] = []
                for row, approval_id, entry, ours in zip(
                    calls,
                    approval_ids,
                    resolved,
                    began_here,
                    strict=failure is None and not stopped,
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
                    made.append((entry, ours or approval_id in decisions))
                # When another round follows, a person may still decide the others.
                kept = [entry for entry, settled in made if settled or not left_out]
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
                live.thread()._append(outcomes, run_id, {"harness": True})
            except Exception:
                if failure is None:
                    raise
            if failure is not None:
                raise failure
            # A decision given meanwhile is acted on now.
            return resolve(live, bounded, judged) if left_out and not stopped else bounded

        options = self._settings(session)
        return session.lock(
            resolve,
            options.get("lock_ttl", _RESOLUTION_LOCK_SECONDS),
            options.get("lock_wait", _RESOLUTION_WAIT_SECONDS),
        )

    @staticmethod
    def _replaced(
        messages: list[ThreadMessage], mode: AgentMode
    ) -> list[tuple[int, list[tuple[dict[str, Any], str]]]]:
        """The gated calls of earlier steps a later step replaced, with no result yet."""
        return replaced_steps(messages, mode.needs_approval)

    @staticmethod
    def _unresolved(
        messages: list[ThreadMessage], mode: AgentMode
    ) -> (
        tuple[
            list[dict[str, Any]],
            list[dict[str, Any]],
            dict[str, dict[str, Any]],
            list[str | None],
            tuple[list[str], bool] | None,
            set[str],
            bool,
            int,
        ]
        | None
    ):
        """The gated calls of the last tool-calling turn that have no result
        yet, each with the approval id of its OWN request (or None), and
        whether the turn repeats a call id."""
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
    ) -> tuple[dict[str, Any], bool, bool]:
        """Record that the approved call is starting, then run it, and say whether
        it was invoked and whether the start was recorded here.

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
            return tool_result_entry(call, _not_available(call.name)), False, False
        refusal, arguments = NOT_OPEN, _for_the_tool(call)
        tool, allowed = (None, None) if arguments is None else _ask_the_policy(offered, call)

        def start(messages: list[ThreadMessage]) -> dict[str, Any] | None:
            nonlocal refusal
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
                    refusal = now["reason"] or "User denied tool execution"
                return None
            if replaced is not None:
                refusal = replaced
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
            return started_row(call.id, call.name, approval_id, step)

        recorded = live.thread()._record_start(start, run_id)
        if not recorded or arguments is None or tool is None:
            return tool_result_entry(call, refusal), False, False
        return (*cls._run_approved(tool, call, arguments), True)

    @classmethod
    def _run_approved(
        cls, tool: HarnessTool, call: ToolCallInput, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Run a call a person approved, whose start is stored, and say it was invoked."""
        try:
            return cls._invoke(tool, call, arguments), True
        except HarnessError as error:
            # The policy was asked before the start, so this is the tool's own error.
            return tool_result_entry(call, what_a_tool_said(f"The tool failed: {error}")), True

    @staticmethod
    def _invoke(
        tool: HarnessTool, call: ToolCallInput, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            result = tool.handle(arguments)
        except HarnessError as error:
            # A refused call propagates. A refusal fed back to the model reads
            # as a retryable failure, which is the opposite of a guard.
            if error.code == "call_not_authorized":
                raise

            return tool_result_entry(call, what_a_tool_said(f"The tool failed: {error}"))
        except Exception as error:  # noqa: BLE001 - a tool is someone else's code
            # A failed tool is a RESULT, not a crashed run: the model can often
            # recover, and losing the whole turn to one bad call is worse.
            return tool_result_entry(call, what_a_tool_said(f"The tool failed: {error}"))

        if isinstance(result, str):
            return tool_result_entry(call, what_a_tool_said(result))
        try:
            return tool_result_entry(call, json.dumps(result))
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
    ) -> AgentResponse:
        session.complete_run(run_id, finish_reason, called)
        self._emit(
            RunFinished(
                run_id=run_id,
                session_key=session.key(),
                finish_reason=finish_reason,
                tool_calls=tuple(called),
                steps=run.ledger.steps,
                cost_usd=None if run.ledger.unmetered_runs > 0 else run.ledger.cost_usd,
                at=_now(),
            )
        )

        return AgentResponse(
            run_id=run_id,
            text=text,
            steps=run.ledger.steps,
            tool_calls=called,
            finish_reason=finish_reason,
            stopped_because=stopped_because,
        )

    def _emit(self, event: RunStarted | RunFinished | RunFailed | ToolApprovalExpired) -> None:
        if self._events is not None:
            self._events.emit(event)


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

    ONLY ``True`` APPROVES. Any other value, also ``1`` or ``"yes"``, is a deny.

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

    approved = approved is True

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
        given = [{"approval_id": each, "approved": approved, "reason": reason} for each in taken]
        return tool_result_row([], given) if given else None

    run = session.run()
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


def _ask_the_policy(
    offered: Sequence[HarnessTool], call: ToolCallInput
) -> tuple[HarnessTool | None, bool | None]:
    """The tool to run this call with, which does not ask again, and whether each
    call policy around it allows the call. What one raises goes to the application.
    Each gets a copy of the arguments: what it changes there reaches nobody else.
    None when a copy cannot be made."""
    tool = next((candidate for candidate in offered if candidate.name == call.name), None)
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
    try:
        return deepcopy(dict(call.arguments))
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
