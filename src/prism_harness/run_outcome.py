"""How a run ended, in the fields every harness reports the same way (G-391.3).

``stop_reason`` is the normalised provider truth: ``end_turn``,
``max_tokens``, ``max_turn_requests`` or ``refusal``; a failed run carries
none (None), so a turn that failed never reads ``end_turn``.

``outcome`` says what the host must do with it: ``completed``, ``empty`` (a
blank end_turn the bounded continuations did not recover; the person got
nothing), ``awaiting_approval``, ``max_steps``, ``max_tokens``, ``refusal``
or ``failed``.

Pure: the three harnesses map the same inputs to the same strings. Mirrors
prism-harness's ``Support/RunOutcome``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

__all__ = [
    "AWAITING_APPROVAL",
    "CANCELLED",
    "COMPLETED",
    "EMPTY",
    "FAILED",
    "MAX_STEPS",
    "MAX_TOKENS",
    "REFUSAL",
    "finish_kind",
    "is_error",
    "legacy_finish",
    "outcome",
    "provider_stop_reason",
    "report",
    "stop_reason",
]

COMPLETED = "completed"
EMPTY = "empty"
AWAITING_APPROVAL = "awaiting_approval"
MAX_STEPS = "max_steps"
MAX_TOKENS = "max_tokens"
REFUSAL = "refusal"
FAILED = "failed"
#: A run its host or a person cancelled (the ledger's ``cancelled`` stop):
#: never ``max_steps``, a budget nobody spent.
CANCELLED = "cancelled"

#: A client's finish string, as the reference's FinishReason it stands for.
_KINDS = {
    "stop": "stop",
    "length": "length",
    "content-filter": "content_filter",
    "content_filter": "content_filter",
    "tool-calls": "tool_calls",
    "tool_calls": "tool_calls",
    "pause": "pause",
    "refusal": "refusal",
    "error": "error",
    "unknown": "unknown",
}

#: A short token, and nothing else: whole string, no trailing newline.
_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,64}", re.ASCII)


def finish_kind(finish: str) -> str:
    """``stop``, ``length``, ``content_filter``, ``tool_calls``, ``pause``,
    ``refusal``, ``error``, ``unknown``, or ``other`` for anything else."""
    return _KINDS.get(finish, "other") if type(finish) is str else "other"


def is_error(finish: str) -> bool:
    return finish_kind(finish) in ("error", "unknown")


def stop_reason(finish: str, awaiting_approval: bool, empty: bool) -> str | None:
    if empty:
        return "end_turn"
    kind = finish_kind(finish)
    if kind == "stop":
        return "end_turn"
    if kind == "length":
        return "max_tokens"
    if kind in ("refusal", "content_filter"):
        return "refusal"
    if kind in ("tool_calls", "pause"):
        # Stopped with calls: for a person (the turn ended on them), or on
        # its step limit with work left.
        return "end_turn" if awaiting_approval else "max_turn_requests"
    return None


def outcome(finish: str, awaiting_approval: bool, empty: bool) -> str:
    if empty:
        return EMPTY
    if awaiting_approval:
        return AWAITING_APPROVAL
    kind = finish_kind(finish)
    if kind == "length":
        return MAX_TOKENS
    if kind in ("refusal", "content_filter"):
        return REFUSAL
    if kind in ("tool_calls", "pause"):
        return MAX_STEPS
    if kind in ("error", "unknown"):
        return FAILED
    return COMPLETED


def legacy_finish(finish: str, empty: bool) -> str:
    """The legacy finish string (the response, ``RunFinished``, the run row):
    an empty run reads ``empty``, NEVER ``stop``, so a host that tests for
    ``stop`` does not take a blank answer for success."""
    return EMPTY if empty else finish


def report(finish: str, empty: bool, stopped_code: str | None = None) -> tuple[str, str | None]:
    """``(outcome, stop_reason)`` for a finish string this port ends a run
    with. Two are the port's own and keep their string: ``budget_exhausted``
    reads as ``cancelled`` / ``cancelled`` when the stop was a cancel
    (``stopped_code`` ``cancelled``; it wins over an empty end), and as
    ``max_steps`` / ``max_turn_requests`` when the run's step, time or cost
    budget ended it; ``awaiting_approval`` reads as ``awaiting_approval`` /
    ``end_turn``. Every other string maps as the reference's FinishReason."""
    if finish == "budget_exhausted" and stopped_code == CANCELLED:
        return CANCELLED, CANCELLED
    if empty or finish == EMPTY:
        return EMPTY, "end_turn"
    if finish == "budget_exhausted":
        return MAX_STEPS, "max_turn_requests"
    if finish == "awaiting_approval":
        return AWAITING_APPROVAL, "end_turn"
    return outcome(finish, False, False), stop_reason(finish, False, False)


def _at(value: object, *path: str | int) -> object:
    for step in path:
        if isinstance(step, int):
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                return None
            if not 0 <= step < len(value):
                return None
            value = value[step]
        else:
            if not isinstance(value, Mapping):
                return None
            value = value.get(step)
    return value


def provider_stop_reason(raw: object) -> str | None:
    """The provider's own stop reason, read from its raw response, or None.

    Only a short token is read (letters, digits, ``_ . : -``, at most 64,
    the whole string): it reaches events and screens, so anything else a
    provider or a proxy put there (prose, a URL) is not passed on. The first
    candidate that is such a token wins.
    """
    if not isinstance(raw, Mapping):
        return None
    candidates = (
        _at(raw, "stop_reason"),  # Anthropic
        _at(raw, "choices", 0, "finish_reason"),  # OpenAI chat, Mistral, OpenRouter
        _at(raw, "candidates", 0, "finishReason"),  # Gemini
        _at(raw, "incomplete_details", "reason"),  # OpenAI responses, incomplete
        _at(raw, "status"),  # OpenAI responses
    )
    for candidate in candidates:
        if type(candidate) is str and _TOKEN.fullmatch(candidate) is not None:
            return candidate
    return None
