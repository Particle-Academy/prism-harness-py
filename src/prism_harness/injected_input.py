"""The rules a person's injected message is held to, spelled once
and identically in every port (the harness-step-input corpus pins them).

An injected message is CONTENT, never control: plain text, size-capped,
delivered as the person's words and nothing else. It carries no trust the
harness grants its own rows, no attachments, no provider options and no cache
hints, so it cannot change what a request asks of a provider beyond adding the
person's text.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = [
    "BLANK_CODEPOINTS",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_PENDING",
    "HARD_MAX_BYTES",
    "HARD_MAX_PENDING",
    "ON_TURN_END",
    "ROW_KEY",
    "already_recorded",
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
#: ``str.strip()`` or ``str.isspace()``: U+3000 is TEXT.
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

    An exact ``str``, or a plain user message, an exact ``dict``
    ``{"type": "user", "content": str}`` and nothing else (a subclass of
    either is refused): no attachments, attributes, provider options, cache
    hints or harness keys. Then non-empty, valid UTF-8 (a lone surrogate is
    not), at most ``max_bytes`` UTF-8 bytes, and not blank.
    """
    if type(message) is str:
        content: object = message
    elif type(message) is dict:
        if set(message.keys()) != _PLAIN_KEYS or message.get("type") != "user":
            return None
        content = message.get("content")
    else:
        return None
    if type(content) is not str:
        return None
    # An exact copy, measured with str's own encoder: what is measured is
    # what is stored.
    text = str.__str__(content)
    if text == "":
        return None
    try:
        size = len(str.encode(text, "utf-8"))
    except UnicodeEncodeError:
        return None
    if size > max_bytes or is_blank(text):
        return None
    return text


def is_blank(text: str) -> bool:
    """Whether ``text`` holds nothing but :data:`BLANK_CODEPOINTS`."""
    return all(ord(char) in _BLANK for char in text)


def already_recorded(
    entries: Sequence[Mapping[str, Any]], rows: Iterable[Mapping[str, Any]]
) -> list[str]:
    """Of the inbox ``entries``, the ids a delivery ALREADY recorded in the
    thread (effectively-once delivery): a worker that died between recording
    them and clearing the inbox must not deliver them again.

    ``rows``: ``{"type", "run_id", "payload"}``. A row counts only when it is
    a ``user`` row with a run id, its ``injected.id`` is the entry's id AND
    its ``content`` is the entry's text. The id is random and never published,
    and a row with other words never matches, so a row a host wrote cannot
    suppress a different message. Pure, so the cross-language corpus drives
    it. In inbox order.
    """
    seen: dict[str, list[str]] = {}
    for row in rows:
        payload = row.get("payload")
        injected = payload.get(ROW_KEY) if isinstance(payload, Mapping) else None
        if (
            row.get("type") != "user"
            or not isinstance(row.get("run_id"), str)
            or not isinstance(injected, Mapping)
            or not isinstance(injected.get("id"), str)
            or not isinstance(payload, Mapping)
            or not isinstance(payload.get("content"), str)
        ):
            continue
        seen.setdefault(injected["id"], []).append(payload["content"])
    return [
        entry["id"]
        for entry in entries
        if isinstance(entry.get("id"), str) and entry.get("text") in seen.get(entry["id"], [])
    ]


def bounded(value: object, default: int, hard: int) -> int:
    """A configured limit: anything but an exact int (a bool or an int
    subclass included) or one below 1 is the default; one above the hard
    maximum is the hard maximum."""
    if type(value) is not int or value < 1:
        return default
    return min(value, hard)
