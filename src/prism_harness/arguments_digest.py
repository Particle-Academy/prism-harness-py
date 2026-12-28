"""``sha256:`` and the hex sha256 of a tool call's arguments, as RFC 8785 writes them.

An event names the arguments of a call by this digest, never by the arguments.
The functions are those of ``tool_policy`` in later versions.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping

__all__ = ["args_digest", "canonical_json"]

_EXACT_INTEGER = 2**53


def _number(value: float) -> str:
    """ECMAScript Number::toString, as RFC 8785 requires."""
    if not math.isfinite(value):
        raise TypeError("Canonical JSON has no representation for a non-finite number.")
    if value == 0:
        return "0"
    if value == int(value) and abs(value) < _EXACT_INTEGER:
        return str(int(value))
    sign = "-" if value < 0 else ""
    mantissa, _, exponent = repr(abs(value)).partition("e")
    whole, _, fraction = mantissa.partition(".")
    digits = whole + fraction
    # The decimal point sits `point` digits into `digits`.
    point = len(whole) + (int(exponent) if exponent else 0)
    stripped = digits.lstrip("0")
    point -= len(digits) - len(stripped)
    digits = stripped.rstrip("0") or "0"
    k = len(digits)
    if k <= point <= 21:
        return sign + digits + "0" * (point - k)
    if 0 < point <= 21:
        return sign + digits[:point] + "." + digits[point:]
    if -6 < point <= 0:
        return sign + "0." + "0" * (-point) + digits
    shift = point - 1
    tail = "." + digits[1:] if k > 1 else ""
    return f"{sign}{digits[0]}{tail}e{'+' if shift > 0 else '-'}{abs(shift)}"


def _utf16(key: str) -> bytes:
    return key.encode("utf-16-be", "surrogatepass")


class _Text(str):
    """Output already formatted, queued between the values still to format."""


def _scalar(value: object) -> str | None:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        # A JSON number is a double: beyond 2**53 it is formatted as one.
        return str(value) if abs(value) < _EXACT_INTEGER else _number(float(value))
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return None


def canonical_json(value: object) -> str:
    """RFC 8785 (JCS): UTF-16 key order, no whitespace, ECMAScript numbers.

    Walked with an explicit stack, never by recursion: tool arguments are
    accepted up to ``_MAX_ARGUMENT_DEPTH`` levels deep, and a digest that ran
    out of call stack on one of them would fail every decision about that call.
    """
    out: list[str] = []
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, _Text):
            out.append(item)
            continue
        scalar = _scalar(item)
        if scalar is not None:
            out.append(scalar)
        elif isinstance(item, (list, tuple)):
            out.append("[")
            pending.append(_Text("]"))
            for index in range(len(item) - 1, -1, -1):
                pending.append(item[index])
                if index > 0:
                    pending.append(_Text(","))
        elif isinstance(item, Mapping):
            out.append("{")
            pending.append(_Text("}"))
            keys = sorted((str(key) for key in item), key=_utf16)
            for index in range(len(keys) - 1, -1, -1):
                key = keys[index]
                pending.append(item[key])
                pending.append(_Text(json.dumps(key, ensure_ascii=False) + ":"))
                if index > 0:
                    pending.append(_Text(","))
        else:
            raise TypeError(f"Canonical JSON has no representation for {type(item).__name__}.")
    return "".join(out)


def args_digest(args: object) -> str:
    """``sha256:`` and the hex sha256 of the arguments' canonical JSON. Never the arguments."""
    canonical = canonical_json({} if args is None else args)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
