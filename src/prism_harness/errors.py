"""Every failure this package raises, each with a stable code."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import Literal

__all__ = ["ErrorCode", "HarnessError"]

#: Only for a lock that was not obtained.
_HELD = "Another worker is holding it, so nothing was done under the lock."
_NOT_TAKEN_OVER = (
    "Its owner cannot be proved dead, so it was not taken over and nothing was done under the lock."
)
_STARTED = "These tool calls of this turn were started before the error: "
_CALLS_NAMED, _CHARACTERS_SHOWN = 20, 100


class ErrorCode(str, Enum):
    """The stable identity of a failure.

    The PHP reference identifies a failure by its exception class and an English
    sentence. A class name does not survive a port and a sentence is not a
    contract, so the code is what a consumer branches on here: treat
    ``HarnessError.code`` as stable and the message as free to change in any
    release. Same decision, and the same reasoning, as ``prism-ai-core``.
    """

    #: A lock on a session key could not be acquired before the wait expired.
    SESSION_LOCKED = "session_locked"
    #: The run no longer owns its session (G-387 round 18 / G-391.5): its
    #: lease lapsed and another worker, or the run reaper, took the session.
    SESSION_LOCK_LOST = "session_lock_lost"
    #: Another run on the session is still live: it holds an unexpired run
    #: lease (G-387 round 18, A10). Nothing was written.
    RUN_LIVE = "run_live"
    OFFER_PROBE_REQUIRED = "offer_probe_required"
    #: A host value (a tool call, an approval request, a tool result or a
    #: decision) whose own reads disagree with what it serialises to: refused
    #: before anything is recorded, run or announced.
    INCONSISTENT_HOST_VALUE = "inconsistent_host_value"
    #: A value a host passes that strict JSON cannot store (an object, a set,
    #: bytes, a cycle, NaN or Infinity): refused, with nothing written.
    UNSERIALISABLE_VALUE = "unserialisable_value"
    #: A store that reports itself volatile was configured for durable state.
    UNSAFE_STATE_CONFIGURATION = "unsafe_state_configuration"
    #: A store slot names a driver nothing is registered under.
    UNKNOWN_STORE_DRIVER = "unknown_store_driver"
    #: A tool was asked for that this session cannot reach.
    TOOL_NOT_AVAILABLE = "tool_not_available"
    #: A run was refused -- by budget, by depth, or by a cancelled ledger.
    RUN_NOT_PERMITTED = "run_not_permitted"
    #: A subagent child session has no saved provider and model binding, so it
    #: may not run outside the subagent runner. The same code in prism-harness.
    CHILD_BINDING_MISSING = "child_binding_missing"
    #: A named agent has spent its ``spend_ceiling`` in this run tree.
    AGENT_SPEND_CEILING_EXCEEDED = "agent_spend_ceiling_exceeded"
    #: A call under a cost cap reported no cost, so the cap cannot be enforced.
    BUDGET_UNPRICED = "budget_unpriced"
    #: A failed model step is terminal and cannot authorize tool execution.
    MODEL_STEP_FAILED = "model_step_failed"
    #: A model reply gave two of its tool calls one id: refused before any of them
    #: runs, and nothing of the reply is stored.
    DUPLICATE_TOOL_CALL_ID = "duplicate_tool_call_id"
    #: A stored payload could not be mapped back into a value object.
    UNMAPPABLE_CONTENT = "unmappable_content"
    #: A model's reply does not say which model made its tool calls.
    UNREPLAYABLE_STORED_CONTENT = "unreplayable_stored_content"
    #: A session was asked to do something needing a runtime it does not have.
    NO_AGENT_RUNTIME = "no_agent_runtime"
    #: A mode was asked for that the application has not configured.
    MODE_NOT_CONFIGURED = "mode_not_configured"
    #: A configured mode is malformed, or names something that does not exist.
    MODE_MALFORMED = "mode_malformed"
    #: A tool policy is defined but the authorizer that would consult it is off.
    UNSAFE_AUTHORIZATION_CONFIGURATION = "unsafe_authorization_configuration"
    #: A tool call was refused by the call-time policy.
    CALL_NOT_AUTHORIZED = "call_not_authorized"
    #: A host tool policy names something that may never run without asking, or is malformed.
    TOOL_POLICY_REFUSED = "tool_policy_refused"
    #: A skill file was asked for that would resolve outside its own skill.
    SKILL_PATH_REFUSED = "skill_path_refused"
    #: A decision named an approval the session is not waiting on (G-354).
    APPROVAL_NOT_PENDING = "approval_not_pending"
    #: A task was added under an id the source already holds.
    DUPLICATE_TASK_ID = "duplicate_task_id"
    #: A worker id or a task id was the empty string.
    TASK_IDENTIFIER_BLANK = "task_identifier_blank"
    #: A task was asked for that this source does not hold.
    TASK_NOT_FOUND = "task_not_found"
    #: A ``done`` or ``failed`` task was released again.
    TASK_ALREADY_TERMINAL = "task_already_terminal"
    #: A lease was acted on by someone who does not hold it.
    TASK_LEASE_NOT_HELD = "task_lease_not_held"
    #: A task outcome was supplied that is not exactly ``done`` or ``failed``.
    TASK_OUTCOME_INVALID = "task_outcome_invalid"
    #: A lease duration was not a finite number of seconds greater than zero.
    TASK_LEASE_INVALID = "task_lease_invalid"
    #: A turn attachment was built from a URL or a path.
    ATTACHMENT_BY_REFERENCE = "attachment_by_reference"
    #: A turn attachment is not an image, document, audio or video.
    ATTACHMENT_NOT_MEDIA = "attachment_not_media"
    #: A turn attachment carries no bytes, no file id and no chunks.
    ATTACHMENT_EMPTY = "attachment_empty"
    #: Attachments were offered with an empty prompt, which sends no user message.
    ATTACHMENT_WITHOUT_PROMPT = "attachment_without_prompt"
    #: A structured turn came back with text holding no readable document.
    STRUCTURED_UNREADABLE = "structured_unreadable"
    #: A structured turn returned a document its schema refuses.
    STRUCTURED_SCHEMA_VIOLATION = "structured_schema_violation"


class HarnessError(Exception):
    """``code`` is a plain string drawn from :class:`ErrorCode`, so a caller can
    compare against either the enum member or the literal.
    """

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        document: str | None = None,
        problems: Sequence[str] = (),
        finish_reason: Literal["error", "unknown"] | None = None,
        lock_owner: Literal["running", "unproven"] | None = None,
    ) -> None:
        super().__init__(message)
        self.code: str = code.value if isinstance(code, ErrorCode) else code
        self.message = message
        if finish_reason is not None and finish_reason not in ("error", "unknown"):
            raise ValueError("Model step finish reason must be error or unknown")
        self.finish_reason = finish_reason
        #: The model's own text, on a structured failure.
        #:
        #: It travels on the error because the first question anyone asks is
        #: "what did it actually say", and an error that answers it turns a
        #: support thread into a log line. It is model output: log it where you
        #: log model output.
        self.document = document
        #: Every way a document missed its schema, rather than only the first.
        self.problems: list[str] = list(problems)
        #: On ``session_locked`` from a ``FileSessionStore``: ``running`` when a
        #: process with the owner's PID runs on this machine (after a crash,
        #: possibly another one that got the same PID), ``unproven`` when the
        #: owner cannot be proved dead (another machine or container, or a record
        #: this machine cannot read or place). Either can outlive its owner and
        #: need an operator; the README says how. ``None`` where no owner was
        #: established.
        self.lock_owner = lock_owner
        #: The tool calls a turn had started when this error ended it, in one
        #: sentence, or an empty text. For the application: no model reads it.
        #: Any other error that ends a turn after a call started has it too.
        self.harness_started_calls = ""

    def __repr__(self) -> str:
        return f"HarnessError(code={self.code!r}, message={self.message!r})"

    # -- factories ---------------------------------------------------------

    @classmethod
    def session_locked(cls, key: str, wait_seconds: float) -> HarnessError:
        """The message never holds the key: a tool's error is read by the model."""
        return cls(
            ErrorCode.SESSION_LOCKED,
            f"Could not acquire the session lock within {wait_seconds}s. {_HELD}",
        )

    @classmethod
    def session_lock_lost(cls) -> HarnessError:
        """The run no longer owns its session (the reference's text, exactly)."""
        return cls(
            ErrorCode.SESSION_LOCK_LOST,
            "session_lock_lost: the harness run no longer owns the session lock.",
        )

    @classmethod
    def unserialisable_value(cls) -> HarnessError:
        """A value a host passes that strict JSON cannot store: refused, with
        nothing written. Also a ``TypeError`` (:class:`UnserialisableValue`).
        One fixed sentence: it names no value."""
        return UnserialisableValue(
            ErrorCode.UNSERIALISABLE_VALUE,
            "A value in this message cannot be stored as JSON, so the message was not recorded.",
        )

    @classmethod
    def inconsistent_host_value(cls, kind: str) -> HarnessError:
        """A host value of ``kind`` (``tool call``, ``approval request``,
        ``tool result`` or ``decision``) whose own reads disagree with its
        stored form: refused before anything happens. Names no value."""
        return cls(
            ErrorCode.INCONSISTENT_HOST_VALUE,
            f"The {kind} passed to the harness does not match its own serialised form, "
            "so it was refused.",
        )

    @classmethod
    def offer_unverifiable(cls) -> HarnessError:
        """A resume whose step cannot be judged by what it recorded when it
        parked (no record it can verify): refused ``offer_probe_required``,
        having written and run nothing. The reference's text."""
        return cls(
            ErrorCode.OFFER_PROBE_REQUIRED,
            "This run may not resume (offer_probe_required): the step it resumes has no "
            "offer record the harness can verify, so none of its calls may run.",
        )

    @classmethod
    def run_live(cls) -> HarnessError:
        """A turn that would act on a session while another run on it is
        still live (its run lease unexpired) is refused, having written
        nothing (G-387 round 18, A10)."""
        return cls(
            ErrorCode.RUN_LIVE,
            "run_live: another run on this session is still running.",
        )

    @classmethod
    def volatile_durable_store(cls, slot: str, driver: str) -> HarnessError:
        """The guard this package exists for.

        A cache is disposable by definition, and the durable slot holds pending
        tool approvals -- a half-executed action waiting on a human. Losing one
        is a correctness failure, not a cache miss, so a store that reports
        itself volatile is refused here rather than accepted and discovered
        later.
        """
        return cls(
            ErrorCode.UNSAFE_STATE_CONFIGURATION,
            f"The [{slot}] slot is configured with the [{driver}] driver, which reports itself "
            "VOLATILE. Durable state (threads, pending tool approvals) must survive a deploy. "
            "Either point this slot at a durable driver, or -- if this store really does persist "
            "-- declare it durable when you register it. That declaration is an assertion about "
            "your infrastructure, not a preference.",
        )

    @classmethod
    def session_lock_owned(
        cls, wait_seconds: float, owner: Literal["running", "unproven"]
    ) -> HarnessError:
        """``session_locked``, with what is known of the owner. Never the key, a path or a PID."""
        return cls(
            ErrorCode.SESSION_LOCKED,
            f"Could not acquire the session lock within {wait_seconds}s. "
            + (_HELD if owner == "running" else _NOT_TAKEN_OVER),
            lock_owner=owner,
        )

    @classmethod
    def unknown_store_driver(cls, slot: str, driver: str) -> HarnessError:
        return cls(
            ErrorCode.UNKNOWN_STORE_DRIVER,
            f"The [{slot}] slot names the driver [{driver}], which is not registered.",
        )

    @classmethod
    def tool_not_available(cls, name: str, available: Sequence[str]) -> HarnessError:
        return cls(
            ErrorCode.TOOL_NOT_AVAILABLE,
            f"The tool [{name}] is not available to this session "
            f"(has: {', '.join(available) or 'none'}).",
        )

    @classmethod
    def run_not_permitted(cls, reason: str) -> HarnessError:
        return cls(ErrorCode.RUN_NOT_PERMITTED, reason)

    @classmethod
    def parked_elsewhere(cls) -> HarnessError:
        """A run may take no further model step: a newer step on its session,
        written by another run or a host after this run read the thread,
        waits on approval (G-387 round 16; a tool's own nested send parked
        the session). Its answer would replace the step a caller was just
        told is waiting. The PHP reference's text."""
        return cls(
            ErrorCode.RUN_NOT_PERMITTED,
            "This run may not take another model step (parked_elsewhere): "
            "a newer step on its session is waiting on approval.",
        )

    @classmethod
    def child_binding_missing(cls) -> HarnessError:
        """A subagent child session has no saved provider and model binding.

        Running it on the root rules would send the child's conversation to a
        provider its declaration did not choose, so it is refused instead.
        """
        return cls(
            ErrorCode.CHILD_BINDING_MISSING,
            "This subagent child session has no saved provider and model binding, "
            "so it may not run outside the subagent runner.",
        )

    @classmethod
    def model_step_failed(cls, finish_reason: Literal["error", "unknown"]) -> HarnessError:
        if finish_reason not in ("error", "unknown"):
            raise ValueError("Model step finish reason must be error or unknown")
        return cls(
            ErrorCode.MODEL_STEP_FAILED,
            f"Model step failed: {finish_reason}.",
            finish_reason=finish_reason,
        )

    @classmethod
    def duplicate_tool_call_id(cls) -> HarnessError:
        """A reply whose tool calls repeat an id, two identical calls included. A
        call without an id repeats none."""
        return cls(
            ErrorCode.DUPLICATE_TOOL_CALL_ID,
            "A provider step gave two of its tool calls the same id, so the step was refused "
            "and nothing of the step was stored.",
        )

    @classmethod
    def calls_of_two_models(cls) -> HarnessError:
        """A reply that switched models partway and does not say which model made
        each of its calls: a call of the model that declined the turn may not
        run. Refused when the reply arrives, before any of its calls runs and
        before anything of the step is stored."""
        return cls(
            ErrorCode.UNREPLAYABLE_STORED_CONTENT,
            "A provider step does not say which model made its tool calls, as when the "
            "provider switched models partway, so the step was refused and nothing of the "
            "step was stored. A client built on prism-ai-core needs version 0.13.0 or later.",
        )

    @classmethod
    def unmappable_content(cls, description: str) -> HarnessError:
        return cls(
            ErrorCode.UNMAPPABLE_CONTENT, f"Could not rebuild stored content: {description}."
        )

    @classmethod
    def mode_not_configured(cls, name: str) -> HarnessError:
        return cls(ErrorCode.MODE_NOT_CONFIGURED, f"Harness mode [{name}] is not configured.")

    @classmethod
    def mode_malformed(cls, name: str, detail: str) -> HarnessError:
        return cls(ErrorCode.MODE_MALFORMED, f"Harness mode [{name}] is malformed: {detail}.")

    @classmethod
    def mode_declaration(cls, message: str) -> HarnessError:
        """A mode declaration refused with the exact sentence the other languages use."""
        return cls(ErrorCode.MODE_MALFORMED, message)

    @classmethod
    def agent_spend_ceiling_exceeded(cls, agent: str, spent: float, ceiling: float) -> HarnessError:
        return cls(
            ErrorCode.AGENT_SPEND_CEILING_EXCEEDED,
            f"This run may not proceed: agent [{agent}] reached its spend ceiling "
            f"({spent:.4f} of {ceiling:.4f} USD used in this run tree).",
        )

    @classmethod
    def budget_unpriced(cls, agent: str, unmetered: int) -> HarnessError:
        """Fail CLOSED: a ceiling the provider gives no numbers for is not a ceiling."""
        return cls(
            ErrorCode.BUDGET_UNPRICED,
            f"This run may not proceed: agent [{agent}] has a spend ceiling, and {unmetered} "
            "of its call(s) reported no cost, so its spend cannot be enforced.",
        )

    @classmethod
    def policy_defined_but_disabled(cls) -> HarnessError:
        """Both at once is the one configuration not to leave in place.

        A defined policy that is never consulted looks like a control to every
        reader and is not one -- every registered tool is offered to every run
        while the code says otherwise.
        """
        return cls(
            ErrorCode.UNSAFE_AUTHORIZATION_CONFIGURATION,
            "A tool authorization policy was supplied, but the authorizer is disabled, so that "
            "policy is never consulted and every registered tool is offered to every run. Either "
            "enable the authorizer, or remove the policy so nothing suggests tool access is being "
            "restricted.",
        )

    @classmethod
    def call_not_authorized(cls, tool: str) -> HarnessError:
        """Raised rather than returned as a tool result.

        A refusal handed back as a result reads to the model as a failure it
        might retry differently, and a denied action being retried is the
        opposite of what a guard is for.
        """
        return cls(
            ErrorCode.CALL_NOT_AUTHORIZED,
            f"This call to [{tool}] was refused by the tool authorization policy.",
        )

    @classmethod
    def skill_path_refused(cls, detail: str) -> HarnessError:
        """A skill name or path that would leave the skill directory.

        Refused rather than sanitised. Silently rewriting a traversal to
        something safe teaches a caller -- or a model -- that the request was
        fine.
        """
        return cls(ErrorCode.SKILL_PATH_REFUSED, f"Refused to read a skill file: {detail}.")

    # -- task lists ---------------------------------------------------------

    @classmethod
    def volatile_task_source(cls, driver: str) -> HarnessError:
        """The same guard as :meth:`volatile_durable_store`, at the task list.

        Shares its CODE deliberately: it is one misconfiguration -- durable
        state pointed at a store that says it cannot keep it -- and a consumer
        branching on ``unsafe_state_configuration`` should catch both. Only the
        prose differs, and prose is outside the contract (0004).
        """
        return cls(
            ErrorCode.UNSAFE_STATE_CONFIGURATION,
            f"A task source was pointed at the [{driver}] store, which reports itself VOLATILE. "
            "A task list is durable state: a half-finished list that vanishes on a deploy is "
            "indistinguishable from a finished one, so losing it is a correctness failure rather "
            "than a cache miss. Point the source at a durable store -- or, if this one really "
            "does persist, declare it durable when you register it.",
        )

    @classmethod
    def approval_given_before(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: its call may already have run, "
            "so approving it is not recorded. Deny it with a reason instead.",
        )

    @classmethod
    def approval_not_asked(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: this conversation holds no question "
            "with that id, so the decision is not recorded.",
        )

    @classmethod
    def approval_without_call(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: its question names no call of its step, "
            "so approving it is not recorded and runs nothing.",
        )

    @classmethod
    def approval_answered(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: its call already has a result, "
            "so approving it is not recorded and runs nothing.",
        )

    @classmethod
    def approval_of_a_stopped_plan(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: the plan its call was proposed under "
            "is no longer active, so approving it is not recorded and runs nothing.",
        )

    @classmethod
    def approval_started(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: it was approved and its call has "
            "already started or has a result, so denying it is not recorded and stops nothing.",
        )

    @classmethod
    def approval_denied(cls, approval_id: str) -> HarnessError:
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"The approval [{approval_id}] is not pending: it was denied, so approving it is "
            "not recorded.",
        )

    @classmethod
    def duplicate_task_id(cls, task_id: str) -> HarnessError:
        return cls(
            ErrorCode.DUPLICATE_TASK_ID,
            f"This source already holds a task with the id [{task_id}]. Ids must be unique "
            "within a source, because a claim, a release and a lease all address a task by it.",
        )

    @classmethod
    def task_identifier_blank(cls, kind: str) -> HarnessError:
        """A blank worker or task id, refused rather than stored.

        One code for both because the caller's move is the same either way:
        supply a non-empty identifier. The prose says which one was blank.
        """
        return cls(
            ErrorCode.TASK_IDENTIFIER_BLANK,
            f"A {kind} identifier was the empty string. It is refused rather than stored: an "
            "empty string is FALSY in PHP, so a blank owner reads as 'unclaimed' to any "
            "implementation testing the field for truth -- a task that is held and looks free.",
        )

    @classmethod
    def task_not_found(cls, task_id: str) -> HarnessError:
        return cls(
            ErrorCode.TASK_NOT_FOUND,
            f"This source holds no task with the id [{task_id}].",
        )

    @classmethod
    def task_already_terminal(cls, task_id: str, state: str) -> HarnessError:
        """Re-releasing a terminal task.

        An ERROR, not a silent no-op. A second release quietly discarded is a
        second worker's evidence being thrown away with nothing to show for it.
        """
        return cls(
            ErrorCode.TASK_ALREADY_TERMINAL,
            f"Task [{task_id}] is already [{state}], which is terminal. Releasing it again is "
            "refused rather than ignored: a silent no-op discards whatever the second caller "
            "had to report. An application that wants the task run again re-queues it.",
        )

    @classmethod
    def task_lease_not_held(cls, task_id: str, detail: str) -> HarnessError:
        return cls(
            ErrorCode.TASK_LEASE_NOT_HELD,
            f"Task [{task_id}] cannot be acted on by this worker: {detail}. Another worker may "
            "already be doing it, so a report from a lapsed holder is refused.",
        )

    @classmethod
    def task_outcome_invalid(cls, value: object) -> HarnessError:
        """An outcome that is not exactly one of the two.

        REFUSED, never resolved, and the direction matters more than the
        refusal. An implementation that treats "anything not `failed`" as
        `done` turns every typo, every casing slip and every empty object into
        the MORE privileged answer -- an agent declaring victory by getting the
        word slightly wrong. `prism-harness-ts` shipped exactly that, and this
        port had the same escalation reached the other way, by ignoring the
        argument entirely.
        """
        return cls(
            ErrorCode.TASK_OUTCOME_INVALID,
            f"[{value!r}] is not a task outcome. It must be exactly 'done' or 'failed' -- not "
            "a different casing, not a synonym, and not absent. A value that cannot be read as "
            "one of the two is refused rather than resolved to either, because resolving it "
            "would always mean choosing an outcome the caller did not ask for.",
        )

    @classmethod
    def task_outcome_not_supplied(cls) -> HarnessError:
        """No outcome at all, which is refused exactly like a malformed one.

        Same code, deliberately. "The agent called ``complete_task``, so it
        meant completion" is the SAME inference that produced the hardcoded
        ``done`` this package shipped and then removed -- reading the privileged
        outcome out of silence, one level up from where it was caught. An agent
        that omitted the field has not stated an outcome, and there is nothing
        to infer from that which is safe to infer.
        """
        return cls(
            ErrorCode.TASK_OUTCOME_INVALID,
            "No task outcome was supplied. It must be stated explicitly as 'done' or 'failed'; "
            "an absent outcome is not a request to complete the task. Inferring the more "
            "privileged answer from silence is the same escalation as coercing an unreadable "
            "one into it.",
        )

    @classmethod
    def task_lease_invalid(cls, seconds: object) -> HarnessError:
        """A lease that is zero, negative, or not a finite number.

        REFUSED, not clamped. A clamped lease is a configuration that silently
        became a different configuration -- this repository has already shipped
        one of those and stayed green the whole time. A zero or negative lease
        is also not merely odd: it expires the instant it is granted, so the
        claim it was meant to protect is stealable by the next caller, and the
        one guarantee this design exists to make quietly stops holding.
        """
        return cls(
            ErrorCode.TASK_LEASE_INVALID,
            f"[{seconds!r}] is not a usable lease. It must be a finite number of seconds "
            "greater than zero. It is refused rather than clamped to something workable: a "
            "lease that expires the moment it is granted leaves the claim it should protect "
            "open to the next caller, and silently substituting a different number would hide "
            "that rather than report it.",
        )

    @classmethod
    def attachment_by_reference(cls, index: int, what: str) -> HarnessError:
        """A turn attachment built from a URL or a path.

        A URL from request input is somebody else's choice of address, and a path's
        contents would go to a third-party model. The same four attachment codes are
        raised by the PHP reference and the TypeScript port.
        """
        return cls(
            ErrorCode.ATTACHMENT_BY_REFERENCE,
            f"Attachment [{index}] was built from {what}. A turn sends media as its bytes or as "
            "a provider file id, never as a URL or path for someone else to resolve. Read the "
            "content yourself and attach the bytes.",
        )

    @classmethod
    def attachment_not_media(cls, index: int, kind: str) -> HarnessError:
        return cls(
            ErrorCode.ATTACHMENT_NOT_MEDIA,
            f"Attachment [{index}] is {kind}, not an image, document, audio or video. A "
            "turn's text belongs in the prompt.",
        )

    @classmethod
    def attachment_empty(cls, index: int) -> HarnessError:
        return cls(
            ErrorCode.ATTACHMENT_EMPTY,
            f"Attachment [{index}] carries nothing to send: no bytes, no file id and no chunks.",
        )

    @classmethod
    def attachment_without_prompt(cls) -> HarnessError:
        """An empty prompt resumes a paused run and sends no user message."""
        return cls(
            ErrorCode.ATTACHMENT_WITHOUT_PROMPT,
            "Attachments need a prompt to travel with. An empty prompt resumes a paused run and "
            "sends no user message, so these attachments would be dropped without a word.",
        )

    @classmethod
    def approval_not_pending(cls, approval_id: str) -> HarnessError:
        """A decision for an approval that is not pending (G-354).

        Accepted, a made-up id was written to the thread, and the resume closed
        the real call as unanswered, cancelling the person's decision; with
        nothing pending, it invited a model turn with no new user message. The
        same code in the PHP reference and the TypeScript port.
        """
        return cls(
            ErrorCode.APPROVAL_NOT_PENDING,
            f"No pending approval has the id [{approval_id}]. "
            "It was never issued, or it has already been answered.",
        )

    @classmethod
    def no_agent_runtime(cls, action: str) -> HarnessError:
        return cls(
            ErrorCode.NO_AGENT_RUNTIME,
            f"This session cannot {action}: it was built without an agent runtime.",
        )

    @classmethod
    def structured_unreadable(cls, document: str) -> HarnessError:
        """A structured turn whose text held no document at all.

        Separate from the schema violation because the caller's next move
        differs: an apology in prose or a truncated answer is a prompting or a
        budget problem, and a document with the wrong shape is a schema one.
        """
        return cls(
            ErrorCode.STRUCTURED_UNREADABLE,
            "The model returned no readable document for a structured turn. Its text is on this "
            "error as document.",
            document=document,
        )

    @classmethod
    def structured_schema_violation(cls, document: str, problems: Sequence[str]) -> HarnessError:
        """Valid JSON, wrong shape.

        NOT coerced, not trimmed to the fields that fit, and never an empty
        document: one that fails the contract arriving as ``{}`` reads to the
        code receiving it exactly like a considered answer of "nothing".
        """
        return cls(
            ErrorCode.STRUCTURED_SCHEMA_VIOLATION,
            "The model returned a document that does not satisfy the schema: " + " ".join(problems),
            document=document,
            problems=problems,
        )


class UnserialisableValue(HarnessError, TypeError):
    """``unserialisable_value``: a ``HarnessError`` that is also the
    ``TypeError`` a value that is not JSON data always raised here."""


def _on_one_line(text: str) -> str:
    """A name or an id for a log: all but plain ASCII, and what frames an id, as its
    code, and no longer than the limit. A code is never cut."""
    shown = []
    for one in text[: _CHARACTERS_SHOWN + 1]:
        code = one.encode("utf-16-be", "surrogatepass").hex()
        plain = " " <= one <= "~" and one not in "[]\\"
        shown.append(
            one if plain else "".join(f"\\u{code[at : at + 4]}" for at in range(0, len(code), 4))
        )
    if len("".join(shown)) <= _CHARACTERS_SHOWN:
        return "".join(shown)
    while len("".join(shown)) > _CHARACTERS_SHOWN - 3:
        shown.pop()
    return "".join([*shown, "..."])


def _name_the_started_calls(error: Exception, calls: Sequence[tuple[str, str | None]]) -> None:
    """Say beside the error which calls, by name and id, its turn had started, in place
    of what it said of an earlier turn. Its message stays: a tool that runs a turn of
    its own hands that to the outer model."""
    said = ""
    if calls:
        named = [
            f"{_on_one_line(name)} [{_on_one_line(call_id) if call_id else 'no id'}]"
            for name, call_id in calls[:_CALLS_NAMED]
        ]
        if len(calls) > _CALLS_NAMED:
            named.append(f"and {len(calls) - _CALLS_NAMED} more")
        said = f"{_STARTED}{', '.join(named)}."
    # Not by setattr() or add_note(): an error of the application may refuse those.
    own = vars(error)
    if said or "harness_started_calls" in own:
        own["harness_started_calls"] = said
    notes = own.get("__notes__", [])
    kept = [note for note in notes if not str(note).startswith(_STARTED)]
    if said and hasattr(error, "add_note"):
        kept.append(said)
    if kept != notes:
        own["__notes__"] = kept
