"""A blank end_turn (G-391.3): a model step that ended cleanly with nothing in it.

No text a person can see, no tool call, no document. Before this the run
completed as ``stop`` with an empty answer, recorded as success.

THE COUNT IS BOUNDED, AND EVERY ATTEMPT IS A REAL STEP. A model (or a prompt
written to make it) that always answers blank must not spin: a continuation
is only taken while the run's own step budget has room, it goes through the
same gates as any step (cancel, time, cost), and the mode's limit is at most
:data:`MAX`. A run that runs out ends EMPTY: visible, never success.

THE CONTINUATION TEXT IS A CONSTANT FROM CONFIG. It is never built from model
output, tool output or the person's input, so it cannot carry an injection.

Mirrors prism-harness's ``Support/BlankTurns``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "DEFAULT_LIMIT",
    "DEFAULT_TEXT",
    "INVISIBLE",
    "MAX",
    "PLACEHOLDER",
    "REASON",
    "ROW_BLANK",
    "ROW_ORIGIN",
    "ROW_REASON",
    "is_blank",
    "limit_for",
    "valid_limit",
    "visibly_empty",
]

#: Why a continuation was sent; stored on its row and on the event.
REASON = "blank_end_turn"

#: Anthropic's documented last-resort continuation.
DEFAULT_TEXT = "Please continue."

DEFAULT_LIMIT = 1

#: The hard ceiling: no mode, and no run, may ask for more.
MAX = 3

#: The codepoints that do not make text visible, and only these: ASCII
#: whitespace (U+0009..U+000D, U+0020), NO-BREAK SPACE, ZERO WIDTH SPACE,
#: ZERO WIDTH NON-JOINER, ZERO WIDTH JOINER, WORD JOINER and the BOM.
#:
#: Spelled out, and spelled identically in all three harnesses, never a
#: language's own ``strip()``/``isspace()`` (the G-36 lesson): each one
#: strips a different set, so three ports would disagree on what "blank" is.
#: Anything not listed here, U+3000 or U+180E say, is content.
INVISIBLE: tuple[int, ...] = (
    0x09,
    0x0A,
    0x0B,
    0x0C,
    0x0D,
    0x20,
    0xA0,
    0x200B,
    0x200C,
    0x200D,
    0x2060,
    0xFEFF,
)

_INVISIBLE = frozenset(INVISIBLE)

#: What a blank turn is SENT as (G-391.3 section 10, measured 2026-12-16):
#: one assistant message holding this text and nothing else (no tool call, no
#: additional content, no thinking), live and on replay, so a continuation
#: never lands right after tool results. Never stored, never configurable:
#: the thread keeps the blank turn as it was, empty and flagged.
PLACEHOLDER = "(no reply)"

#: Row keys, beside (never inside) the message content. Honoured only on a
#: row the runtime wrote itself (see :mod:`prism_harness.thread`).
ROW_BLANK = "harness_blank"
ROW_ORIGIN = "harness_origin"
ROW_REASON = "harness_reason"


def visibly_empty(text: str) -> bool:
    """Whether ``text`` holds nothing but codepoints of :data:`INVISIBLE`.

    Iterates code points; a lone surrogate (text that is not well-formed, as
    a ``surrogateescape`` decode of bad bytes leaves) is content, never
    empty. Anything that is not a ``str`` is not empty either.
    """
    if type(text) is not str:
        return False
    for character in text:
        point = ord(character)
        if 0xD800 <= point <= 0xDFFF or point not in _INVISIBLE:
            return False
    return True


def _empty_value(value: object) -> bool:
    """Absent, null or an empty list/mapping: the reference's ``?? []`` then
    ``=== []``. Anything else (a string, ``False``, a number) is something."""
    return value is None or (type(value) in (list, dict, tuple) and len(value) == 0)  # type: ignore[arg-type]


def is_blank(
    finish_reason: str,
    text: str,
    tool_calls: Sequence[object],
    additional_content: Mapping[str, Any] | None = None,
    structured: object = None,
) -> bool:
    """Whether a step was blank: it ended cleanly (the client's ``stop``,
    which is Anthropic's ``end_turn``), with no client or server tool call,
    no visible text and, when a document was asked for, no document (null or
    an empty mapping). A step holding only thinking is blank. A length stop,
    a refusal, a pause and every other finish never are: each is reported as
    what it is."""
    if finish_reason != "stop" or len(tool_calls) != 0:
        return False
    extra = additional_content if additional_content is not None else {}
    if not _empty_value(extra.get("provider_tool_calls")) or not _empty_value(
        extra.get("provider_tool_results")
    ):
        return False
    if not _empty_value(structured):
        return False
    return visibly_empty(text)


def valid_limit(value: object) -> bool:
    """A whole number from 0 to :data:`MAX`. Never a bool (a subclass of int
    here), a float or a numeric string: coercing one would lift the bound a
    model that always answers blank is held to."""
    return type(value) is int and 0 <= value <= MAX


def limit_for(mode: int, requested: int | None) -> int:
    """The mode's limit, lowered (never raised) by what the run asked for.

    :raises ValueError: when the run asks for more than the mode allows.
    """
    if requested is None:
        return mode
    if requested > mode:
        raise ValueError(
            "A run may lower blank_continuations, never raise it: "
            f"it asked for {requested} and its mode allows {mode}."
        )
    return requested
