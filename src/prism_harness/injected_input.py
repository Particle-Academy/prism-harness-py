"""The rules a person's injected message is held to (G-391.4), spelled once
and identically in every port (the harness-step-input corpus pins them).

An injected message is CONTENT, never control: plain text, size-capped,
delivered as the person's words and nothing else. It carries no trust the
harness grants its own rows, no attachments, no provider options and no cache
hints, so it cannot change what a request asks of a provider beyond adding the
person's text.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "BLANK_CODEPOINTS",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_PENDING",
    "HARD_MAX_BYTES",
    "HARD_MAX_PENDING",
    "ON_TURN_END",
    "ROW_KEY",
    "bounded",
    "is_blank",
    "text_of",
]

#: Default and hard maximum of undelivered messages a session's inbox holds.
DEFAULT_MAX_PENDING = 5
HARD_MAX_PENDING = 20

#: Default and hard maximum size of one message, in UTF-8 BYTES.
DEFAULT_MAX_BYTES = 16384
HARD_MAX_BYTES = 65536

#: ``next_turn`` (default): what the turn did not deliver opens the next turn.
#: ``continue``: the run takes one more step for it.
ON_TURN_END = ("next_turn", "continue")

#: The codepoints a message may not consist of alone: ASCII whitespace, NBSP,
#: the zero-width space/joiners, word joiner and BOM. An explicit set, never
#: ``str.strip()`` or ``str.isspace()`` (the G-36 lesson): U+3000 is TEXT.
BLANK_CODEPOINTS = (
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
_BLANK = frozenset(BLANK_CODEPOINTS)

#: The durable payload key on an injected row, beside the message itself.
ROW_KEY = "injected"

#: The only keys a plain user message may carry to be injected.
_PLAIN_KEYS = frozenset({"type", "content"})


def text_of(message: str | Mapping[str, Any], max_bytes: int) -> str | None:
    """The text of ``message``, or None when it is not a message a person may
    inject.

    A string, or a plain user message ``{"type": "user", "content": str}``
    and nothing else: no attachments, attributes, provider options, cache
    hints or harness keys. Then non-empty, valid UTF-8 (a lone surrogate is
    not), at most ``max_bytes`` UTF-8 bytes, and not blank.
    """
    if isinstance(message, str):
        text = message
    elif isinstance(message, Mapping):
        if set(message.keys()) != _PLAIN_KEYS or message.get("type") != "user":
            return None
        content = message.get("content")
        if not isinstance(content, str):
            return None
        text = content
    else:
        return None
    if text == "":
        return None
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        return None
    if size > max_bytes or is_blank(text):
        return None
    return text


def is_blank(text: str) -> bool:
    """Whether ``text`` holds nothing but :data:`BLANK_CODEPOINTS`."""
    return all(ord(char) in _BLANK for char in text)


def bounded(value: object, default: int, hard: int) -> int:
    """A configured limit: a non-int (a bool included) or one below 1 is the
    default; one above the hard maximum is the hard maximum."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        return default
    return min(value, hard)
