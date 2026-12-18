"""The one boundary rule for host-supplied data (G-387 round 18).

Every value a host hands the harness to check and store (a row, a tool call,
an approval request, a result, a decision) is copied ONCE, at the entry
point, to the plain data a store keeps, and every check, event and write
uses only that copy. Nothing a host object does when it is read again (a
property, ``__getattr__``, ``to_dict``, an iterator, a ``__bool__`` that
changes) can make a check see one value while the store keeps another.
"""

from __future__ import annotations

import json
import math
from typing import Any

from prism_harness.errors import HarnessError


def stored_form(value: Any) -> Any:
    """``value`` as a store keeps it: the JSON round trip
    :class:`~prism_harness.stores.file.FileSessionStore` makes, so every
    store sees the same plain data. A tuple becomes a list; a ``str``,
    ``int``, ``float``, ``dict`` or ``list`` subclass becomes its plain
    type, read once. A value JSON cannot hold (an object, a set, a ``to_dict``
    or an iterator a host passes) raises ``TypeError``."""
    return json.loads(json.dumps(value, allow_nan=False))


#: The host value kinds a disagreeing value is refused in, by name.
TOOL_CALL = "tool call"
APPROVAL_REQUEST = "approval request"
TOOL_RESULT = "tool result"
DECISION = "decision"

#: A host row's lists that carry host value objects, and their kind.
_ROW_VALUES = (
    ("tool_calls", TOOL_CALL),
    ("tool_approval_requests", APPROVAL_REQUEST),
    ("tool_results", TOOL_RESULT),
    ("tool_approval_responses", DECISION),
    # A 0.1.0 thread's separate request row (``type: tool_approval_request``).
    ("approvals", APPROVAL_REQUEST),
)

#: The row type whose own top-level fields are a decision (a 0.3.0 thread's
#: singular decision row), read as one by every decision reader.
_DECISION_ROW = "tool_approval_response"

#: The identifier fields of each host value kind: each one present (not
#: None) must be an exact ``str`` (:func:`exact_text`).
_ID_FIELDS = {
    TOOL_CALL: ("id", "name", "result_id", "reasoning_id"),
    APPROVAL_REQUEST: ("approval_id", "tool_call_id"),
    TOOL_RESULT: ("tool_call_id", "tool_name", "tool_call_result_id"),
    DECISION: ("approval_id",),
}

#: A row field whose values carry identifiers under other names than their
#: kind's: a 0.1.0 request row's ``approvals`` are read by their ``id`` (as
#: both the approval id and the call id).
_FIELD_IDS = {
    "approvals": ("id", "approval_id", "tool_call_id"),
}

#: The provider item lists an assistant row's ``additional_content`` may
#: carry, and the identifier fields each item names a call by (a Chat
#: Completions entry also by its ``function.name``).
_ITEM_IDS = {
    "output_items": ("id", "call_id", "name"),
    "content_blocks": ("id", "name"),
    "tool_calls": ("id", "name"),
}

#: A 0.1.0 result row (``type: tool_result`` with no ``tool_results`` list)
#: carries its one result in its own fields, read by these names.
_LEGACY_RESULT_IDS = ("tool_call_id", "name", "tool_call_result_id")


def exact_text(value: Any, kind: str) -> str:
    """An identifier as it is accepted: exactly a ``str`` (``type(value) is
    str``). Anything else -- bytes, a number, a bool, another object, or a
    ``str`` subclass, which can present one value to ``==``, ``hash`` or
    ``str`` while serialising another -- raises ``inconsistent_host_value``
    naming ``kind``, before anything is written."""
    if type(value) is not str:
        raise HarnessError.inconsistent_host_value(kind)
    return value


def stored_ids_exact(row: Any) -> None:
    """The ONE check on what is written: each identifier field of every
    value object a STORED row carries (its tool calls, approval requests,
    tool results and decisions, as the store keeps them), when present, is
    exactly a ``str``; else ``inconsistent_host_value`` naming the kind, and
    nothing is written. Run on the stored form right before the write, so
    no value that presents one thing and serialises another passes."""
    if not isinstance(row, dict):
        return
    for field, kind in _ROW_VALUES:
        listed = row.get(field)
        if isinstance(listed, list):
            for value in listed:
                _exact_ids(value, kind, _FIELD_IDS.get(field))
    single = row.get("tool_approval_response")
    if isinstance(single, dict):
        _exact_ids(single, DECISION)
    if row.get("type") == _DECISION_ROW:
        _exact_ids(row, DECISION)
    if _legacy_result(row):
        _exact_ids(row, TOOL_RESULT, _LEGACY_RESULT_IDS)
    _provider_item_ids_exact(row)


def _provider_item_ids_exact(row: Any) -> None:
    """Each identifier of every provider item ``row``'s ``additional_content``
    carries (:data:`_ITEM_IDS`), as JSON reads it, checked by
    :func:`exact_text` as a tool call's: an item is tied to its call by
    these, so one that is not exactly a ``str`` is refused, never cast."""
    if not isinstance(row, dict):
        return
    content = row.get("additional_content")
    if not isinstance(content, dict):
        return
    try:
        fields = dict(content) if type(content) is dict else dict(content.items())
    except (TypeError, ValueError):
        raise HarnessError.unserialisable_value() from None
    for key, names in _ITEM_IDS.items():
        listed = fields.get(key)
        if not isinstance(listed, list | tuple):
            continue
        for item in _as_json_reads(listed):
            _exact_ids(item, TOOL_CALL, names)
            if isinstance(item, dict) and key == "tool_calls":
                function = item.get("function")
                _exact_ids(function, TOOL_CALL, ("name",))


def _legacy_result(row: dict[str, Any]) -> bool:
    """Whether ``row`` is a 0.1.0 result row, as the readers take it: a
    ``tool_result`` row with neither a ``tool_results`` nor a
    ``tool_approval_responses`` list."""
    return (
        row.get("type") == "tool_result"
        and not isinstance(row.get("tool_results"), list | tuple)
        and not isinstance(row.get("tool_approval_responses"), list | tuple)
    )


def _exact_ids(value: Any, kind: str, names: tuple[str, ...] | None = None) -> None:
    """Each identifier field ``value`` carries for ``kind`` (or the fields
    ``names``, where its readers take them by other names), as JSON reads
    it, checked by :func:`exact_text` when present."""
    if not isinstance(value, dict):
        return
    try:
        fields = dict(value) if type(value) is dict else dict(value.items())
    except (TypeError, ValueError):
        raise HarnessError.unserialisable_value() from None
    for field in _ID_FIELDS.get(kind, ()) if names is None else names:
        if fields.get(field) is not None:
            exact_text(fields[field], kind)


def checked_form(value: Any, kind: str, names: tuple[str, ...] | None = None) -> Any:
    """``value``'s stored form (:func:`stored_form`), once its own reads are
    shown to agree with it: keys by iteration, values by ``[k]``, items by
    iteration and by index, and a scalar's ``==``, ``!=``, ``hash``, ``str``
    and ``format``, compared with what JSON stores. A ``dict``, ``list``,
    ``str``, ``int`` or ``float`` subclass that reads otherwise raises
    ``inconsistent_host_value`` naming ``kind``, never a value; an honest
    subclass (extra attributes, nothing overridden) passes. Its identifier
    fields are checked first: each present one must be an exact ``str``."""
    _exact_ids(value, kind, names)
    stored = entry_form(value)
    if not agrees(value, stored):
        raise HarnessError.inconsistent_host_value(kind)
    return stored


def host_row(row: Any) -> Any:
    """A host row's stored form, once each value object it carries (its
    tool calls, approval requests and tool results, as JSON reads them) is
    shown to agree with its own (:func:`checked_form`). The row is read ONCE
    (a ``dict`` subclass through ``items()``, as JSON reads it) and each of
    those values is stored as the very copy that was checked. The row's
    other fields follow the copy alone: they are what is stored."""
    if not isinstance(row, dict):
        return entry_form(row)
    try:
        fields = dict(row) if type(row) is dict else dict(row.items())
    except (TypeError, ValueError):
        raise HarnessError.unserialisable_value() from None
    for field, kind in _ROW_VALUES:
        listed = fields.get(field)
        if isinstance(listed, list | tuple):
            fields[field] = [
                checked_form(value, kind, _FIELD_IDS.get(field)) for value in _as_json_reads(listed)
            ]
    # The singular decision a decision row may carry instead of the list:
    # checked as its siblings are, before it is flattened to its stored form.
    single = fields.get("tool_approval_response")
    if isinstance(single, dict):
        fields["tool_approval_response"] = checked_form(single, DECISION)
    if fields.get("type") == _DECISION_ROW:
        # The row IS the decision: its approval id read as the readers read
        # it, before it is flattened to its stored form.
        _exact_ids(fields, DECISION)
    if _legacy_result(fields):
        # The row IS its one result: its ids read as the readers read them.
        _exact_ids(fields, TOOL_RESULT, _LEGACY_RESULT_IDS)
    # Read ONCE, as JSON reads it, to plain containers: the check below and
    # the stored form both use this copy (its scalars kept as given, so an
    # identifier that is not exactly a str is still refused).
    extra = fields.get("additional_content")
    if isinstance(extra, dict):
        fields["additional_content"] = read_once(extra)
    _provider_item_ids_exact(fields)
    return entry_form(fields)


def read_once(value: Any) -> Any:
    """``value``'s containers copied to plain ``dict`` and ``list``, each read
    once as JSON reads it (a ``dict`` subclass through ``items()``, a list or
    tuple through its storage); every other value is kept as given, for
    :func:`entry_form` to store or refuse."""
    try:
        return _copied(value)
    except (TypeError, ValueError, RecursionError):
        raise HarnessError.unserialisable_value() from None


def _copied(value: Any) -> Any:
    if isinstance(value, dict):
        pairs = dict.items(value) if type(value) is dict else value.items()
        return {key: _copied(item) for key, item in list(pairs)}
    if isinstance(value, list | tuple):
        return [_copied(item) for item in _as_json_reads(value)]
    return value


def entry_form(value: Any) -> Any:
    """:func:`stored_form`, where a host value enters: a value strict JSON
    cannot store (an object, a set, bytes, a cycle, NaN or Infinity) raises
    ``unserialisable_value`` (also a ``TypeError``), with nothing written."""
    try:
        return stored_form(value)
    except (TypeError, ValueError, RecursionError):
        raise HarnessError.unserialisable_value() from None


def _as_json_reads(listed: list[Any] | tuple[Any, ...]) -> list[Any]:
    """The items JSON writes for a list or tuple: its storage, whatever a
    subclass's iteration says."""
    if isinstance(listed, list):
        return list(list.__iter__(listed))
    return list(tuple.__iter__(listed))


_EXACT = (dict, list, str, int, float, bool, type(None))


def agrees(value: Any, stored: Any) -> bool:
    """Whether ``value``'s own reads agree with ``stored``, its stored form."""
    try:
        return _walk(value, stored)
    except Exception:  # noqa: BLE001 - a read that fails is a read that disagrees
        return False


def _walk(value: Any, stored: Any) -> bool:
    """The walk, iterative (any depth JSON accepts, no recursion limit)."""
    pending: list[tuple[Any, Any]] = [(value, stored)]
    while pending:
        value, stored = pending.pop()
        kind = type(value)
        if value is None or kind is bool:
            if value is not stored:
                return False
        elif isinstance(value, dict):
            if not isinstance(stored, dict):
                return False
            keys = list(iter(value))
            written = [_key(key) for key in keys]
            if len(set(written)) != len(written) or set(written) != set(stored):
                return False
            pending.extend((value[key], stored[at]) for key, at in zip(keys, written, strict=True))
        elif isinstance(value, list | tuple):
            if not isinstance(stored, list):
                return False
            items = list(iter(value))
            if len(items) != len(stored) or len(value) != len(stored):
                return False
            if kind not in (*_EXACT, tuple) and any(
                value[at] is not item for at, item in enumerate(items)
            ):
                return False
            pending.extend(zip(items, stored, strict=True))
        elif isinstance(value, str | int | float):
            if kind is str or kind is int:
                if type(stored) is not kind or value != stored:
                    return False
            elif kind is float:
                if type(stored) is not float or not (
                    value == stored or (math.isnan(float(value)) and math.isnan(stored))
                ):
                    return False
            elif not _scalar(value, stored):
                return False
        else:
            return False
    return True


def _key(key: Any) -> str:
    """The key JSON writes for ``key``, refusing one whose reads disagree."""
    if type(key) is str:
        return key
    written = next(iter(json.loads(json.dumps({key: 0}))))
    if isinstance(key, str) and not _scalar(key, written):
        raise ValueError("a key that reads otherwise")
    if (
        isinstance(key, int | float)
        and type(key) not in (int, float, bool)
        and not _scalar(key, json.loads(json.dumps(key)))
    ):
        raise ValueError("a key that reads otherwise")
    return str(written)


def _scalar(value: Any, stored: Any) -> bool:
    """A ``str``, ``int`` or ``float`` subclass reads as its stored value: it
    compares, hashes, prints and formats as the plain value does, and is not
    equal to what the plain value is not equal to."""
    base = str if isinstance(value, str) else float if isinstance(value, float) else int
    if type(stored) is not base and not (base is float and type(stored) is int):
        return False
    other = _beside(stored)
    return (
        bool(value == stored)
        and bool(stored == value)
        and not bool(value != stored)
        and not bool(value == other)
        and bool(value != other)
        and hash(value) == hash(stored)
        and str(value) == str(stored)
        and format(value) == format(stored)
    )


def _beside(stored: Any) -> Any:
    """A plain value the stored one is not equal to."""
    return stored + chr(0) if isinstance(stored, str) else stored + 1
