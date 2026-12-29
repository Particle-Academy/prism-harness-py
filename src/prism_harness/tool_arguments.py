"""Whether a tool call's arguments can be used."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

# The deepest nesting accepted. A provider wraps the arguments in its own request
# envelope, and the PHP reference encodes that request with a depth limit of 512,
# so the limit leaves room for the deepest envelope.
_MAX_ARGUMENT_DEPTH = 500

_INTEGER_KEY = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)

_CONTROL_ESCAPES = {
    "\x08": "\\b",
    "\x09": "\\t",
    "\x0a": "\\n",
    "\x0c": "\\f",
    "\x0d": "\\r",
}


def usable_arguments(value: Any) -> dict[str, Any] | None:
    """The arguments as a map of named values, or ``None`` when unusable.

    This package has no dependency on prism core, so this is core's
    classification, spelled the same way in each language.

    An empty string, the text ``0``, ``null``, an empty list and an empty object
    all mean no arguments, and read as ``{}``. Anything else that is not a map
    of named values, or that a follow-up request could not carry, is refused.
    """
    if value is None or (isinstance(value, str) and value in ("", "0")):
        return {}

    decoded = value

    if isinstance(value, str):
        try:
            decoded = _decode(value)
        except (ValueError, RecursionError):
            return None

    if decoded is None or (isinstance(decoded, list) and not decoded):
        return {}

    if not isinstance(decoded, Mapping):
        return None

    mapped = dict(decoded)

    if any(_is_integer_key(key) for key in mapped) or not _can_be_sent_back(mapped):
        return None

    return mapped


def _refuse_constant(name: str) -> Any:
    """``NaN`` and ``Infinity`` are not JSON; Python's decoder accepts them."""
    raise ValueError(f"{name} is not valid JSON")


def _decode(text: str) -> Any:
    try:
        return json.loads(text, parse_constant=_refuse_constant)
    except ValueError:
        return json.loads(
            _escape_control_characters_in_strings(text), parse_constant=_refuse_constant
        )


def _has_lone_surrogate(text: str) -> bool:
    return not text.isascii() and any("\ud800" <= char <= "\udfff" for char in text)


def _is_finite_number(value: float) -> bool:
    """Whether the number fits a double, which is what the other languages hold."""
    if isinstance(value, float):
        return math.isfinite(value)

    try:
        float(value)
    except OverflowError:
        return False

    return True


def _can_be_sent_back(root: dict[str, Any]) -> bool:
    """Walked a level at a time, so deep input cannot overflow the call stack."""
    level: list[Any] = [root]
    depth = 1

    while level:
        following: list[Any] = []

        for value in level:
            if isinstance(value, dict):
                for key in value:
                    if (
                        not isinstance(key, str)
                        or key.startswith("\x00")
                        or _has_lone_surrogate(key)
                    ):
                        return False
                items = value.values()
            else:
                items = value

            for item in items:
                if isinstance(item, bool):
                    continue
                if isinstance(item, (int, float)):
                    if not _is_finite_number(item):
                        return False
                elif isinstance(item, str):
                    if _has_lone_surrogate(item):
                        return False
                elif isinstance(item, (list, tuple, dict)):
                    if depth >= _MAX_ARGUMENT_DEPTH:
                        return False
                    following.append(item)

        level = following
        depth += 1

    try:
        json.dumps(root, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False

    return True


def _is_integer_key(key: object) -> bool:
    """A key PHP would store as an integer: canonical decimal, within 64 bits."""
    if isinstance(key, int):
        return True

    # Twenty characters is the longest 64-bit integer, with its sign.
    if not isinstance(key, str) or len(key) > 20 or _INTEGER_KEY.fullmatch(key) is None:
        return False

    return -(2**63) <= int(key) <= 2**63 - 1


def _escape_control_characters_in_strings(raw: str) -> str:
    """Escape raw control characters inside JSON string literals.

    Anything else is left as it is, so that the decode refuses it: a control
    character outside a string, or straight after a backslash, has no value it
    can be repaired to.
    """
    result: list[str] = []
    in_string = False
    escaped = False

    for char in raw:
        if ord(char) <= 0x1F:
            if in_string and not escaped:
                result.append(_CONTROL_ESCAPES.get(char, f"\\u{ord(char):04x}"))
            else:
                result.append(char)
            escaped = False
            continue

        result.append(char)

        if escaped:
            escaped = False
        elif in_string and char == "\\":
            escaped = True
        elif char == '"':
            in_string = not in_string

    return "".join(result)


#: The bounds of a whole number the reference holds as an integer; past them
#: it holds a double.
_INT64 = (-(2**63), 2**63 - 1)


def arguments_as_json(arguments: Mapping[str, Any]) -> str:
    """The canonical JSON text of a call's usable arguments, byte for byte as
    the reference core writes it (``ToolCall::argumentsAsJson()``: PHP's
    ``json_encode`` with no flags). No spaces; ``/`` escaped; every non-ASCII
    character escaped, as surrogate pairs above the BMP (U+2028 and U+2029
    included); a number as a PHP double prints (:func:`_php_number`), a whole
    number outside 64 bits held as a double. Iterative, so deep arguments
    cannot overflow the call stack."""
    out: list[str] = []
    # Each entry: (True, text already decided) or (False, a value to write).
    stack: list[tuple[bool, Any]] = [(False, dict(arguments))]
    while stack:
        literal, value = stack.pop()
        if literal:
            out.append(value)
            continue
        if isinstance(value, Mapping):
            parts: list[tuple[bool, Any]] = [(True, "{")]
            for index, (key, item) in enumerate(value.items()):
                if index:
                    parts.append((True, ","))
                parts.append((True, _php_string(str(key)) + ":"))
                parts.append((False, item))
            parts.append((True, "}"))
            stack.extend(reversed(parts))
        elif isinstance(value, list):
            parts = [(True, "[")]
            for index, item in enumerate(value):
                if index:
                    parts.append((True, ","))
                parts.append((False, item))
            parts.append((True, "]"))
            stack.extend(reversed(parts))
        elif isinstance(value, str):
            out.append(_php_string(value))
        elif value is None:
            out.append("null")
        elif isinstance(value, bool):
            out.append("true" if value else "false")
        elif isinstance(value, int) and _INT64[0] <= value <= _INT64[1]:
            out.append(str(value))
        elif isinstance(value, (int, float)):
            out.append(_php_number(float(value)))
        else:
            raise TypeError(f"not a JSON value: {type(value).__name__}")
    return "".join(out)


def _php_string(text: str) -> str:
    # ensure_ascii writes lowercase \uXXXX, surrogate pairs above the BMP, and
    # the same short escapes PHP writes; PHP also escapes the solidus. PHP
    # leaves DEL (U+007F) raw where ensure_ascii escapes it, so each DEL-free
    # run is encoded on its own and the runs are joined by a raw DEL; replacing
    # the escape afterwards would also hit an escaped backslash followed by
    # the text "u007f".
    runs = [json.dumps(run, ensure_ascii=True)[1:-1] for run in text.split("\x7f")]
    return ('"' + "\x7f".join(runs) + '"').replace("/", r"\/")


def _php_number(number: float) -> str:
    """A double as PHP's ``json_encode`` prints it (serialize_precision -1):
    the shortest digits that round-trip; an integral value with no fraction;
    the exponent form (``1.0e+20``, ``1.5e-7``: at least one fractional
    digit, a signed exponent) when the decimal point falls more than three
    places before the first digit or more than 17 after it."""
    if number == 0:
        return "-0" if math.copysign(1.0, number) < 0 else "0"
    sign = "-" if number < 0 else ""
    shortest = Decimal(repr(abs(number))).as_tuple()
    digits = "".join(str(digit) for digit in shortest.digits).rstrip("0") or "0"
    point = len(shortest.digits) + int(shortest.exponent)
    if (point < -3) if point < 0 else (point > 17):
        power = point - 1
        return f"{sign}{digits[0]}.{digits[1:] or '0'}e{'+' if power >= 0 else '-'}{abs(power)}"
    if point <= 0:
        return f"{sign}0.{'0' * -point}{digits}"
    if point >= len(digits):
        return f"{sign}{digits}{'0' * (point - len(digits))}"
    return f"{sign}{digits[:point]}.{digits[point:]}"
