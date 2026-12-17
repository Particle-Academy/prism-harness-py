"""A bounded copy of plain JSON, for what a model client is handed."""

from __future__ import annotations

import json
import math
from typing import Any

from prism_harness.errors import ErrorCode, HarnessError

__all__ = ["PLAIN_JSON_MAX_BYTES", "PLAIN_JSON_MAX_DEPTH", "plain_json_copy"]

#: Deepest nesting a copied value may have; the root object is level 1.
PLAIN_JSON_MAX_DEPTH = 64
#: Largest a copied value may be, measured as compact UTF-8 JSON.
PLAIN_JSON_MAX_BYTES = 1_048_576


def plain_json_copy(value: object, what: str) -> dict[str, Any]:
    """A fresh deep copy of a JSON object: plain dicts, lists and JSON scalars.

    What a model client is handed (a tool's schema, the mode's provider
    options, a structured turn's schema) is its own data: it shares no mutable
    object with the host's configuration, and nothing callable survives the
    copy.

    REFUSED, with ``json_value_refused``: a cycle, nesting deeper than
    :data:`PLAIN_JSON_MAX_DEPTH`, more than :data:`PLAIN_JSON_MAX_BYTES` of JSON,
    a float that is not finite (NaN, Infinity), a key that is not a string, and
    any value that is not a dict, list, tuple, str, int, float, bool or None. A
    ``__proto__`` key is dropped. The same rules, and the same limits, as the
    TypeScript port's ``plainJsonCopy``.
    """
    if not isinstance(value, dict):
        raise _refused(what, "it is not a map")
    size = 0
    ancestors: set[int] = set()

    def count(amount: int) -> None:
        nonlocal size
        size += amount
        if size > PLAIN_JSON_MAX_BYTES:
            raise _refused(what, f"it is larger than {PLAIN_JSON_MAX_BYTES} bytes")

    def text(item: str) -> None:
        # A UTF-8 encoding is never shorter than its code point count.
        if len(item) > PLAIN_JSON_MAX_BYTES:
            count(len(item))
        count(len(json.dumps(item, ensure_ascii=False).encode("utf-8")))

    def copy(item: object, depth: int) -> Any:
        if item is None:
            count(4)
            return None
        if isinstance(item, bool):
            count(4 if item else 5)
            return bool(item)
        if isinstance(item, str):
            text(item)
            return str(item)
        if isinstance(item, int):
            count(len(str(int(item))))
            return int(item)
        if isinstance(item, float):
            if not math.isfinite(item):
                raise _refused(what, "it holds a number that is not finite")
            count(len(json.dumps(float(item), allow_nan=False)))
            return float(item)
        if not isinstance(item, (dict, list, tuple)):
            raise _refused(what, f"it holds a {type(item).__name__}")
        if depth > PLAIN_JSON_MAX_DEPTH:
            raise _refused(what, f"it is nested deeper than {PLAIN_JSON_MAX_DEPTH} levels")
        if id(item) in ancestors:
            raise _refused(what, "it holds a cycle")
        ancestors.add(id(item))
        count(2)
        result: Any
        if isinstance(item, dict):
            mapped: dict[str, Any] = {}
            for key, entry in item.items():
                if not isinstance(key, str):
                    raise _refused(what, "it holds a key that is not a string")
                if key == "__proto__":
                    continue
                text(key)
                count(2)
                mapped[str(key)] = copy(entry, depth + 1)
            result = mapped
        else:
            listed: list[Any] = []
            for entry in item:
                count(1)
                listed.append(copy(entry, depth + 1))
            result = listed
        ancestors.discard(id(item))
        return result

    copied: dict[str, Any] = copy(value, 1)
    return copied


def _refused(what: str, why: str) -> HarnessError:
    return HarnessError(ErrorCode.JSON_VALUE_REFUSED, f"The {what} is refused: {why}.")
