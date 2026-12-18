"""Wire ids: every tool call a request sends under an id no earlier row of the
request used (harness-thread-rows 0.10.0; the shared vectors in prism-parity
``tools/harness-wire-ids``), so a provider that requires unique tool call ids
accepts every request of the session.

One USED set per request, filled oldest row first with every id the request
emits: call ids, result ids, Responses item ids and call ids. The first
occurrence of an id is sent as stored. A later call whose id is in USED is
sent under the first candidate not in USED, for n = 1, 2, 3, ...: ``<id>_<n>``
when the id is entirely in ``[A-Za-z0-9_-]`` and the candidate is at most 64
characters; otherwise ``<p>_<h>`` (see :func:`_candidate`). A call whose
result id equals its id keeps the two equal; a Responses item id and call id
are each renamed by the same rule, so the item id keeps its ``fc_`` prefix.

Each result is sent with its call's wire ids. Results that share an id answer
that id's calls of the turn IN ORDER, never re-paired by what they carry.
Wherever a call's id (or its result id) repeats anywhere in the request, in
another turn as well as in its own, a result whose own tool name or arguments
are not its call's is refused (a result with absent or empty arguments makes
no claim through them); only an id that appears once in the whole request
leaves its result uncompared. Replayed provider content that holds no call (a
``tool_use`` block, or a Responses ``function_call`` item, beyond the calls of
its row) counts as well: by its id, and a Responses item by its call_id too,
when finding the ids that repeat; and a result naming it is compared with its
stored name and arguments. A result
pairs only with the calls of the latest turn: a run of assistant rows with
tool calls that only a tool-result row ends. A result naming no call of its
turn is sent under its own id unless an earlier row used it. An ambiguous
pairing (a turn's id with fewer or more results than calls, a result naming
an earlier turn's call, a contradiction) is refused with
``duplicate_tool_call_id`` before anything is sent.

Provider content replayed from storage follows its call: a ``tool_use``
block, and a Responses ``function_call`` item (its id and call_id), is sent
under the wire ids of the call it carries; an approval request names its
call's wire id.

Only the request changes. The rows given are never modified (a row that
changes is a new object), the rows as stored keep the original ids, and an
approval stays bound to the stored call. A wire id depends only on earlier
rows, so request k is sent again unchanged inside request k+1.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from prism_harness.errors import HarnessError

__all__ = ["with_wire_ids"]

#: The wire alphabet, and the cap on a wire id the harness mints.
_ALPHABET = re.compile(r"[A-Za-z0-9_-]+")
_OUTSIDE = re.compile(r"[^A-Za-z0-9_-]")
_CAP = 64


@dataclass
class _TurnCall:
    id: str
    result_id: str | None
    wire: str
    wire_result: str | None
    #: The call's tool name, or None when it has none.
    name: str | None
    #: The call's arguments in canonical JSON, or None when they are not a
    #: map (or are recorded as unusable).
    arguments_key: str | None
    #: Whether its id, or its result id, repeats anywhere in the request.
    repeated: bool = False
    #: Whether it is stored as unusable (``arguments_malformed``).
    malformed: bool = False


@dataclass
class _Loose:
    """Replayed provider content of a row that holds none of its calls."""

    id: str
    call_id: str | None
    name: str | None
    arguments_key: str | None
    #: Whether it is stored as unusable (a call ``arguments_malformed``, an
    #: item carrying the unusable record).
    malformed: bool = False


def with_wire_ids(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` (the request view, oldest first) with every call, result,
    approval request and replayed provider item under its wire id. Raises
    :class:`HarnessError` ``duplicate_tool_call_id`` when a result cannot be
    paired with exactly one call."""
    ids, call_ids = _request_counts(rows)

    def repeats(id_: str, result_id: str | None) -> bool:
        # A call with no result id is sent with its own id as its call id.
        return ids.get(id_, 0) > 1 or call_ids.get(id_ if result_id is None else result_id, 0) > 1

    used: set[str] = set()

    def claim(id_: str) -> str:
        if id_ not in used:
            used.add(id_)
            return id_
        n = 1
        while True:
            candidate = _candidate(id_, n)
            if candidate not in used:
                used.add(candidate)
                return candidate
            n += 1

    turn: list[_TurnCall] = []
    taken: dict[str, int] = {}
    # Whether a tool-result row has ended the current turn.
    ended = True
    # The latest assistant row's replayed content that holds none of its calls.
    loose: list[_Loose] = []

    def close_turn() -> None:
        for id_, count in taken.items():
            calls = sum(1 for call in turn if call.id == id_)
            if 0 < count < calls:
                raise HarnessError.duplicate_tool_call_id()

    out: list[dict[str, Any]] = []
    for row in rows:
        if row.get("type") == "assistant":
            listed = row.get("tool_calls")
            calls = listed if isinstance(listed, list) else []
            loose = _unheld(row)
            if not any(isinstance(c, dict) and isinstance(c.get("id"), str) for c in calls):
                out.append(dict(row))
                continue
            if ended:
                close_turn()
                turn, taken, ended = [], {}, False

            own: list[_TurnCall] = []
            sent_calls: list[Any] = []
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    sent_calls.append(call)
                    continue
                wire = claim(call["id"])
                result_id = call["result_id"] if isinstance(call.get("result_id"), str) else None
                wire_result = (
                    None
                    if result_id is None
                    else wire
                    if result_id == call["id"]
                    else claim(result_id)
                )
                own.append(
                    _TurnCall(
                        id=call["id"],
                        result_id=result_id,
                        wire=wire,
                        wire_result=wire_result,
                        name=call["name"] if isinstance(call.get("name"), str) else None,
                        arguments_key=None
                        if call.get("arguments_malformed") is True
                        else _canonical_key(call.get("arguments")),
                        repeated=repeats(call["id"], result_id),
                        malformed=call.get("arguments_malformed") is True,
                    )
                )
                if wire == call["id"] and wire_result == result_id:
                    sent_calls.append(call)
                else:
                    renamed = {**call, "id": wire}
                    if result_id is not None:
                        renamed["result_id"] = wire_result
                    sent_calls.append(renamed)
            turn.extend(own)

            if not any(c.wire != c.id or c.wire_result != c.result_id for c in own):
                out.append(dict(row))
                continue
            changed: dict[str, Any] = {**row, "tool_calls": sent_calls}
            requests = row.get("tool_approval_requests")
            if isinstance(requests, list):
                changed["tool_approval_requests"] = [
                    _request_as_sent(request, own) for request in requests
                ]
            extra = row.get("additional_content")
            if isinstance(extra, dict):
                changed["additional_content"] = _with_replayed_ids(extra, own)
            out.append(changed)
            continue

        listed = row.get("tool_results")
        if row.get("type") == "tool_result" and isinstance(listed, list):
            ended = True
            any_changed = False
            results: list[Any] = []
            for result in listed:
                if not isinstance(result, dict) or not isinstance(result.get("tool_call_id"), str):
                    results.append(result)
                    continue
                id_ = result["tool_call_id"]
                same = [call for call in turn if call.id == id_]
                if not same:
                    # A result naming replayed content that holds no call is
                    # compared with that content where its id repeats.
                    held = next(
                        (
                            entry
                            for entry in loose
                            if entry.id == id_
                            or (
                                entry.call_id is not None
                                and result.get("tool_call_result_id") == entry.call_id
                            )
                        ),
                        None,
                    )
                    if (
                        held is not None
                        and repeats(held.id, held.call_id)
                        and _contradicts(held, result)
                    ):
                        raise HarnessError.duplicate_tool_call_id()
                    # A result naming no call of its turn: its own id, unless
                    # an earlier row used it (a late result: ambiguous).
                    if id_ in used:
                        raise HarnessError.duplicate_tool_call_id()
                    used.add(id_)
                    own_result = result.get("tool_call_result_id")
                    if isinstance(own_result, str) and own_result != id_:
                        used.add(own_result)
                    results.append(result)
                    continue
                index = taken.get(id_, 0)
                if index >= len(same):
                    raise HarnessError.duplicate_tool_call_id()
                taken[id_] = index + 1
                paired = same[index]
                # Replayed content holding no call, under this call's id, is
                # compared with the result as well: it is never sent with a
                # result it contradicts.
                if any(
                    (
                        entry.id == id_
                        or (
                            entry.call_id is not None
                            and result.get("tool_call_result_id") == entry.call_id
                        )
                    )
                    and repeats(entry.id, entry.call_id)
                    and _contradicts(entry, result)
                    for entry in loose
                ):
                    raise HarnessError.duplicate_tool_call_id()
                # Same-id results answer that id's calls in order and are
                # never re-paired by what they carry: where the id repeats
                # anywhere in the request, one whose own tool name or
                # arguments are not its in-order call's is ambiguous.
                if paired.repeated and _contradicts(paired, result):
                    raise HarnessError.duplicate_tool_call_id()
                result_id = result.get("tool_call_result_id")
                wire_result = (
                    paired.wire_result
                    if isinstance(result_id, str) and result_id == paired.result_id
                    else result_id
                )
                if paired.wire == id_ and wire_result == result_id:
                    results.append(result)
                    continue
                any_changed = True
                results.append(
                    {**result, "tool_call_id": paired.wire, "tool_call_result_id": wire_result}
                )
            out.append({**row, "tool_results": results} if any_changed else dict(row))
            continue

        out.append(dict(row))
    close_turn()
    return out


def _request_counts(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    """How many calls of the whole request hold each id, and each result id
    (a call with none counted by its own id, the call id it is sent with),
    every row counted; replayed content that holds no call counts as a call,
    by its id and, a Responses item, its call_id."""
    ids: dict[str, int] = {}
    call_ids: dict[str, int] = {}
    for row in rows:
        if row.get("type") != "assistant":
            continue
        listed = row.get("tool_calls")
        for call in listed if isinstance(listed, list) else []:
            if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                continue
            ids[call["id"]] = ids.get(call["id"], 0) + 1
            # A call with no result id is sent with its own id as its call id
            # (a Responses call_id); ids and call ids are counted apart.
            result_id = call["result_id"] if isinstance(call.get("result_id"), str) else call["id"]
            call_ids[result_id] = call_ids.get(result_id, 0) + 1
        for entry in _unheld(row):
            ids[entry.id] = ids.get(entry.id, 0) + 1
            if entry.call_id is not None:
                call_ids[entry.call_id] = call_ids.get(entry.call_id, 0) + 1
    return ids, call_ids


def _unheld(row: Mapping[str, Any]) -> list[_Loose]:
    """A row's replayed ``tool_use`` blocks and ``function_call`` items that
    hold none of its calls, tied as :func:`_with_replayed_ids` ties them."""
    extra = row.get("additional_content")
    if not isinstance(extra, dict):
        return []
    listed = row.get("tool_calls")
    calls = [
        _Loose(
            id=call["id"],
            call_id=None,
            name=call["name"] if isinstance(call.get("name"), str) else None,
            arguments_key=None
            if call.get("arguments_malformed") is True
            else _canonical_key(call.get("arguments")),
            malformed=call.get("arguments_malformed") is True,
        )
        for call in (listed if isinstance(listed, list) else [])
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    ]
    found: list[_Loose] = []
    for key, kind in (("content_blocks", "tool_use"), ("output_items", "function_call")):
        items = extra.get(key)
        if not isinstance(items, list):
            continue
        held = _holders(items, kind, calls)
        for at, item in enumerate(items):
            if at in held or not _is_item(item, kind):
                continue
            name, arguments_key, malformed = _item_identity(item, kind)
            call_id = item.get("call_id") if kind == "function_call" else None
            found.append(
                _Loose(
                    id=item["id"],
                    call_id=call_id if isinstance(call_id, str) else None,
                    name=name,
                    arguments_key=arguments_key,
                    malformed=malformed,
                )
            )
    return found


def _is_item(item: object, kind: str) -> bool:
    """Whether ``item`` is a ``tool_use`` block or ``function_call`` item
    (``kind``) with an id."""
    return isinstance(item, dict) and item.get("type") == kind and isinstance(item.get("id"), str)


#: How a row stores arguments that cannot be used, on a call and on its item
#: (``thread_rows.UNUSABLE_ARGUMENTS_RECORD``, which imports this module).
_UNUSABLE = "]"


def _item_identity(item: Mapping[str, Any], kind: str) -> tuple[str | None, str | None, bool]:
    """A replayed item's tool name, its arguments in canonical JSON, and
    whether it carries the unusable record."""
    name = item.get("name") if isinstance(item.get("name"), str) else None
    value = item.get("input" if kind == "tool_use" else "arguments")
    if value == _UNUSABLE:
        return name, None, True
    if kind == "function_call" and isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = None
    return name, _canonical_key(value), False


def _holders(
    items: Sequence[Any], kind: str, calls: Sequence[_TurnCall | _Loose]
) -> dict[int, int]:
    """Which call each replayed item holds, as item index to call index: the
    first call not yet held that has the item's id, its tool name and its
    arguments (as canonical JSON, or both stored as unusable). Never by
    position: an item that matches no such call holds none."""
    held: dict[int, int] = {}
    taken: set[int] = set()
    for at, item in enumerate(items):
        if not _is_item(item, kind):
            continue
        name, key, malformed = _item_identity(item, kind)
        match = next(
            (
                n
                for n, c in enumerate(calls)
                if n not in taken
                and c.id == item["id"]
                and c.name == name
                and ((key is not None and c.arguments_key == key) or (malformed and c.malformed))
            ),
            None,
        )
        if match is not None:
            taken.add(match)
            held[at] = match
    return held


def _contradicts(call: _TurnCall | _Loose, result: Mapping[str, Any]) -> bool:
    """Whether a result names a different tool, or carries different
    arguments, than the call it is paired with. A result whose arguments are
    absent or empty (a 0.3.0 row, which reads as ``{}``, included) makes no
    claim through them."""
    name = result.get("tool_name")
    if call.name is not None and isinstance(name, str) and name != call.name:
        return True
    args = result.get("args")
    if not isinstance(args, dict) or not args:
        return False
    return call.arguments_key is not None and _canonical_key(args) != call.arguments_key


def _canonical_key(value: object) -> str | None:
    """A map in canonical JSON (keys sorted at every depth), or None for
    anything else."""
    if not isinstance(value, dict):
        return None
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _candidate(id_: str, n: int) -> str:
    """The n-th candidate for a repeated id: ``<id>_<n>`` when the id is
    entirely in ``[A-Za-z0-9_-]`` and that is at most 64 characters;
    otherwise ``<p>_<h>``, where ``<h>`` is the first 16 lowercase hex
    characters of SHA-256 over the UTF-8 bytes of the id, U+000A and decimal
    n, and ``<p>`` is the id with every character outside the alphabet
    removed, cut to its first 47 characters, or ``id`` when nothing is
    left."""
    plain = f"{id_}_{n}"
    if _ALPHABET.fullmatch(id_) and len(plain) <= _CAP:
        return plain
    digest = hashlib.sha256(f"{id_}\n{n}".encode()).hexdigest()[:16]
    prefix = _OUTSIDE.sub("", id_)[:47]
    return f"{prefix or 'id'}_{digest}"


def _request_as_sent(request: Any, calls: Sequence[_TurnCall]) -> Any:
    if not isinstance(request, dict) or not isinstance(request.get("tool_call_id"), str):
        return request
    call = next((c for c in calls if c.id == request["tool_call_id"]), None)
    if call is None or call.wire == call.id:
        return request
    return {**request, "tool_call_id": call.wire}


def _with_replayed_ids(additional: Mapping[str, Any], calls: Sequence[_TurnCall]) -> dict[str, Any]:
    """Provider content replayed with a row, each tool call it carries named
    by its own call's wire ids (the call :func:`_holders` ties it to); a
    ``function_call`` item's call_id is renamed as its call's result id, or,
    for a call with none, as its call's wire id."""

    def rename(items: list[Any], kind: str) -> list[Any]:
        held = _holders(items, kind, calls)
        out: list[Any] = []
        for at, item in enumerate(items):
            if at not in held:
                out.append(item)
                continue
            call = calls[held[at]]
            renamed = {**item, "id": call.wire}
            if kind == "function_call" and isinstance(item.get("call_id"), str):
                if item["call_id"] == call.result_id:
                    renamed["call_id"] = call.wire_result
                elif call.result_id is None and item["call_id"] == call.id:
                    # A call with no call id is sent with its wire id as one.
                    renamed["call_id"] = call.wire
            out.append(renamed)
        return out

    renamed = dict(additional)
    if isinstance(additional.get("content_blocks"), list):
        renamed["content_blocks"] = rename(additional["content_blocks"], "tool_use")
    if isinstance(additional.get("output_items"), list):
        renamed["output_items"] = rename(additional["output_items"], "function_call")
    return renamed
