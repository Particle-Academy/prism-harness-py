"""A bounded copy of plain JSON, for what a model client is handed."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any, cast

from prism_harness.errors import ErrorCode, HarnessError

__all__ = ["PLAIN_JSON_MAX_BYTES", "PLAIN_JSON_MAX_DEPTH", "plain_json_copy"]

#: Deepest nesting a copied value may have; the root object is level 1.
PLAIN_JSON_MAX_DEPTH = 64
#: Largest a copied value may be, measured as compact UTF-8 JSON (see
#: :func:`plain_json_copy`).
PLAIN_JSON_MAX_BYTES = 1_048_576


def plain_json_copy(value: object, what: str) -> dict[str, Any]:
    """A fresh deep copy of a JSON object: plain dicts, lists and JSON scalars.

    What a model client is handed (a tool's schema, the mode's provider
    options, a structured turn's schema) is its own data: it shares no mutable
    object with the host's configuration, and nothing callable survives the
    copy.

    A SUBCLASS NEVER SPEAKS FOR ITSELF. Every value is converted with its BASE
    type's own method (``str.__str__``, ``int.__int__``, ``float.__float__``,
    ``dict.items``, ``list.copy``), and the converted value is what is checked,
    measured and returned, so no override decides what is counted or what the
    client receives, and no code of the value's runs during the copy.

    REFUSED, always with ``json_value_refused``: a cycle, nesting deeper than
    :data:`PLAIN_JSON_MAX_DEPTH`, more than :data:`PLAIN_JSON_MAX_BYTES` of JSON,
    a float that is not finite (NaN, Infinity), an int too long to write, a
    string or key holding a lone surrogate, a key that is not a string, and any
    value that is not a dict, list, tuple, str, int, float, bool or None. A
    ``__proto__`` key is dropped.

    The size is the compact UTF-8 JSON of the copy, counted as it is made, so
    exactly :data:`PLAIN_JSON_MAX_BYTES` is accepted. Numbers are counted as
    Python writes them, which the TypeScript port does differently for some
    floats (``1.0``, ``1e16``), so the limit is a bound on the JSON size rather
    than the bytes on the wire. The TypeScript port's ``plainJsonCopy`` applies
    the same rules and limits; the boundary cases both agree on are pinned in
    ``tests/fixtures/plain-json-vectors.json``.
    """
    size = 0
    ancestors: set[int] = set()

    def count(amount: int) -> None:
        nonlocal size
        size += amount
        if size > PLAIN_JSON_MAX_BYTES:
            raise _refused(what, f"it is larger than {PLAIN_JSON_MAX_BYTES} bytes")

    def text(item: str) -> str:
        # A UTF-8 encoding is never shorter than its code point count.
        if len(item) > PLAIN_JSON_MAX_BYTES:
            count(len(item))
        try:
            item.encode("utf-8")
        except UnicodeEncodeError:
            raise _refused(what, "it holds a lone surrogate") from None
        count(len(json.dumps(item, ensure_ascii=False).encode("utf-8")))
        return item

    def copy(item: object, depth: int) -> Any:
        kind = type(item)
        if item is None:
            count(4)
            return None
        if issubclass(kind, bool):
            converted = item is True
            count(4 if converted else 5)
            return converted
        if issubclass(kind, str):
            return text(str.__str__(cast("str", item)))
        if issubclass(kind, int):
            number = int.__int__(cast("int", item))
            try:
                written = str(number)
            except ValueError:
                raise _refused(what, "it holds an integer too long to write") from None
            count(len(written))
            return number
        if issubclass(kind, float):
            real = float.__float__(cast("float", item))
            if not math.isfinite(real):
                raise _refused(what, "it holds a number that is not finite")
            count(len(json.dumps(real, allow_nan=False)))
            return real
        if not issubclass(kind, (dict, list, tuple)):
            raise _refused(what, f"it holds a {kind.__name__}")
        if depth > PLAIN_JSON_MAX_DEPTH:
            raise _refused(what, f"it is nested deeper than {PLAIN_JSON_MAX_DEPTH} levels")
        if id(item) in ancestors:
            raise _refused(what, "it holds a cycle")
        ancestors.add(id(item))
        count(2)
        result: Any
        if issubclass(kind, dict):
            mapped: dict[str, Any] = {}
            for key, entry in list(dict.items(cast("dict[object, object]", item))):
                if not issubclass(type(key), str):
                    raise _refused(what, "it holds a key that is not a string")
                name = str.__str__(cast("str", key))
                if name == "__proto__":
                    continue
                text(name)
                count(2 if mapped else 1)
                mapped[name] = copy(entry, depth + 1)
            result = mapped
        else:
            entries: Sequence[Any] = (
                list.copy(cast("list[Any]", item))
                if issubclass(kind, list)
                else tuple.__getitem__(cast("tuple[Any, ...]", item), slice(None))
            )
            listed: list[Any] = []
            for entry in entries:
                if listed:
                    count(1)
                listed.append(copy(entry, depth + 1))
            result = listed
        ancestors.discard(id(item))
        return result

    try:
        if not issubclass(type(value), dict):
            raise _refused(what, "it is not a map")
        copied: dict[str, Any] = copy(value, 1)
    except HarnessError as error:
        if error.code == ErrorCode.JSON_VALUE_REFUSED:
            raise
        raise _refused(what, "it could not be copied") from error
    except (ValueError, TypeError, RuntimeError, RecursionError, OverflowError) as error:
        raise _refused(what, "it could not be copied") from error
    return copied


def _refused(what: str, why: str) -> HarnessError:
    return HarnessError(ErrorCode.JSON_VALUE_REFUSED, f"The {what} is refused: {why}.")
