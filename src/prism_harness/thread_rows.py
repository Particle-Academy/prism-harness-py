"""The rows a run writes to a thread, in the shape the PHP reference stores.

prism-harness stores Prism's own messages: an assistant turn carries its tool
calls (arguments and provider ids included), its provider state and its
approval requests; a tool result turn carries every result of a step and any
approval decisions. These builders write exactly that, with the row's ``type``
beside it, so a thread written here reads the same as one written there.
prism-parity's ``harness-thread-rows`` corpus pins it.
"""

from __future__ import annotations

import functools
import json
import math
import operator
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, ParamSpec, TypeVar

from prism_harness.errors import HarnessError
from prism_harness.tool_arguments import arguments_as_json, usable_arguments
from prism_harness.tool_policy import args_digest
from prism_harness.wire_ids import with_wire_ids

__all__ = [
    "ANSWERS_STEP",
    "CALL_BINDING",
    "ENDED_BY_START",
    "INTERRUPTED_RESULT",
    "REPEATED_CALL_ID",
    "STARTED",
    "SUPERSEDED",
    "SUPERSEDED_RESULT",
    "ToolCallInput",
    "assistant_row",
    "call_results",
    "ended_by_start_row",
    "is_tool_step",
    "last_tool_step",
    "placed_rows",
    "placed_view",
    "request_view",
    "requested_step",
    "thread_view",
    "tool_result_entry",
    "tool_result_row",
]


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _reading(reader: Callable[_P, _R]) -> Callable[_P, _R]:
    """A public reader: the scope of one top-level call, inside which the
    index of a list is checked once (see :func:`_index`).

    Readers MUST stay synchronous (G-387 round 18, A12): the per-call index
    cache is thread-local and scoped by call depth, so a reader that awaited,
    or handed its rows to another thread mid-call, could read an index
    another call built for a list since changed in place."""

    @functools.wraps(reader)
    def read(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        depth = getattr(_INDEXES, "depth", 0)
        _INDEXES.depth = depth + 1
        try:
            return reader(*args, **kwargs)
        finally:
            _INDEXES.depth = depth
            if not depth:
                _INDEXES.verified = None

    return read


@dataclass(frozen=True)
class ToolCallInput:
    id: str
    name: str
    arguments: Mapping[str, Any]
    result_id: str | None = None
    reasoning_id: str | None = None
    reasoning_summary: Sequence[Any] | None = None


#: The marker on an approval request whose call was stored exactly as the model
#: sent it. 0.5.2 and earlier wrote none, and stored a call that a client handed
#: over as no arguments, which earlier cores also did for a bare number or
#: boolean on the wire, as ``{}``. Such an approval expires instead of running.
ARGUMENTS_AS_SENT = 1


def is_marked(request: Mapping[str, Any]) -> bool:
    """Whether an approval request carries the marker, as an integer and nothing else."""
    value = request.get("arguments_format")
    return type(value) is int and value == ARGUMENTS_AS_SENT


def assistant_row(
    content: str,
    tool_calls: Sequence[ToolCallInput],
    additional_content: Mapping[str, Any] | None = None,
    approval_requests: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    def stored(call: ToolCallInput) -> dict[str, Any]:
        # Never a conversion that could spread a string or a list into a map
        # (``dict(["ab"])`` is ``{"a": "b"}``): arguments that are not a map
        # of named values are stored as the core marker, flagged.
        usable = usable_arguments(call.arguments)
        row = {
            "id": call.id,
            "name": call.name,
            "arguments": {} if usable is None else usable,
            "result_id": call.result_id,
            "reasoning_id": call.reasoning_id,
            "reasoning_summary": list(call.reasoning_summary)
            if call.reasoning_summary is not None
            else None,
        }
        return as_stored_call(row) if usable is None else row

    return {
        "type": "assistant",
        "content": content,
        "tool_calls": [stored(call) for call in tool_calls],
        "additional_content": dict(additional_content or {}),
        "tool_approval_requests": [dict(request) for request in approval_requests],
    }


def tool_result_entry(call: ToolCallInput, result: str) -> dict[str, Any]:
    return {
        "tool_call_id": call.id,
        "tool_name": call.name,
        # Never spread (see assistant_row): unusable arguments are {}.
        "args": usable_arguments(call.arguments) or {},
        "result": result,
        "tool_call_result_id": call.result_id,
        "artifacts": [],
    }


def tool_result_row(
    results: Sequence[Mapping[str, Any]], decisions: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_results": [dict(entry) for entry in results],
        "tool_approval_responses": [dict(decision) for decision in decisions],
    }


def ended_by_start_row(
    calls: Sequence[ToolCallInput],
    approval_ids: Sequence[str | None],
    results: Sequence[Mapping[str, Any]] = (),
    decisions: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The tool result row a runner start's task row closes the calls still
    pending on a child with (G-387): the results the step already had, then
    each ended call with the one fixed :data:`DELEGATION_ENDED` result (its
    arguments and provider ids kept), the decisions, and LAST on the row the
    harness's own mark, ``{approval_ids: [...]}``: the approvals those calls
    were asked under (``approval_ids``, each call's OWN, paired by
    :func:`paired_requests`, None for a call asked nothing), in CALL order. The
    PHP reference's row, so a thread reads the same in every language;
    prism-parity's ``harness-thread-rows`` corpus pins it (``write:
    ended_by_start``)."""
    approvals = [
        approval
        for _, approval in zip(calls, approval_ids, strict=True)
        if isinstance(approval, str) and approval
    ]
    row = tool_result_row(
        [*results, *(tool_result_entry(call, DELEGATION_ENDED) for call in calls)], decisions
    )
    row[ENDED_BY_START] = {"approval_ids": list(dict.fromkeys(approvals))}
    return row


@_reading
def thread_view(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The thread as the model is shown it.

    Rows written by 0.1.0 read in today's shape, and consecutive tool result
    rows fold into one. An approval leaves several in a row: the results of the
    calls a stopped step did run, the decisions, and the results written when
    the run resumes. Rows are never rewritten, so all of them stay stored; shown
    to a provider separately, a tool output would go twice. Folded, a result is
    keyed by its tool call id, tool name and arguments (never the id alone; see
    :func:`_fold`) and a decision by its approval id, and a later one replaces
    an earlier one in the earlier one's position.

    And each result is shown ONCE, in its own step's segment (G-387 round 14):
    a tool result row that is not next to the earlier ones (a host's row sits
    between them) adds no copy of a result or a decision that segment has
    already shown (see :func:`_once`).
    """
    return _as_decided(_folded(rows), rows)


@_reading
def placed_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The thread as a READER takes it (the PHP reference's placed rows):
    :func:`placed_view` except that the open calls of a step at the TAIL of
    the thread (nothing follows it) are left open. Nothing has answered them
    yet; every request answers them (:func:`placed_view`): a resume sends
    :data:`INTERRUPTED_RESULT`, and a new message's supersede stores the
    replaced result first (G-387 round 18, the thr-0055 tail)."""
    return _placed(rows, open_tail=True)


def placed_view(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The thread as a PROVIDER is sent it (G-387 round 15), the PHP
    reference's ``placedRows()`` then the fold of :func:`thread_view`, over
    the rows as :meth:`~prism_harness.thread.Thread.rows` reads them:

    - a started row is never replayed, and a started call with no result is
      given ONE result, :data:`INTERRUPTED_RESULT`;
    - a harness row whose honoured mark names a step is replayed in that
      step's own result run (after the step and the result and system rows
      that follow it), not where it sits;
    - a step that is not the paused step whose requested call has no outcome
      (a thread an older version wrote) is given the replaced result, and
      every other call of it with no outcome the interrupted one (G-387
      round 16), so every tool call a provider is sent has a result;
    - a request repeating an approval id an earlier step asked for is void,
      and not replayed; an assistant row that is not a step replays with no
      requests;
    - each decision is replayed as the one that STANDS (G-401): a denial when
      any decision recorded for its approval is one."""
    return _placed(rows, open_tail=False)


def request_view(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What a request SENDS: :func:`placed_view`, then every call under a
    wire id no earlier row of the request used, each result with its own
    call's wire ids (:mod:`prism_harness.wire_ids`). Raises
    :class:`~prism_harness.errors.HarnessError` ``duplicate_tool_call_id``,
    before anything is sent, when a result cannot be paired with exactly one
    call, and ``unreplayable_stored_content`` when a stored block or item
    under a call's id names another tool. The rows as stored, and every
    reader, keep the original ids.

    A user row is sent in the reference's form: with its additional content
    and attributes, empty (``[]``, as the reference writes an empty list),
    when it was stored without them, as a turn with no attachments is. A
    running turn's request and the replay of the same rows send the same
    row; the stored row never changes."""
    _refuse_foreign_tool_names(rows)
    return [_user_row_as_sent(row) for row in with_wire_ids(placed_view(rows))]


def _refuse_foreign_tool_names(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse, before anything is built or sent, a stored ``tool_use`` block
    or ``function_call`` item under one of its row's call ids (a Responses
    item also by its call_id, the call's result id) whose tool name is not
    that call's (an item with no name included), whatever its arguments.
    Checked before any pairing, and never left to the view, which would
    drop such content."""
    for row in without_copied_calls(rows):
        if row.get("type") != "assistant":
            continue
        calls = _dicts(row.get("tool_calls"))
        extra = row.get("additional_content")
        if not calls or not isinstance(extra, dict):
            continue
        for key, kind in (("content_blocks", "tool_use"), ("output_items", "function_call")):
            for item in _dicts(extra.get(key)):
                if item.get("type") != kind:
                    continue
                named = {
                    call.get("name")
                    for call in calls
                    if (isinstance(item.get("id"), str) and item["id"] == call.get("id"))
                    or (
                        kind == "function_call"
                        and isinstance(item.get("call_id"), str)
                        and item["call_id"]
                        == (
                            call.get("result_id")
                            if isinstance(call.get("result_id"), str)
                            else call.get("id")
                        )
                    )
                }
                if named and _item_tool_name(item) not in named:
                    raise HarnessError.unreplayable_stored_content()


def _item_tool_name(item: Mapping[str, Any]) -> str | None:
    """The tool name a stored call item carries: its own ``name``, or a
    nested ``function.name``; None for none."""
    if isinstance(item.get("name"), str):
        return str(item["name"])
    function = item.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return str(function["name"])
    return None


def _user_row_as_sent(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("type") != "user" or (
        "additional_content" in row and "additional_attributes" in row
    ):
        return row
    return {
        "type": row["type"],
        "content": row.get("content", ""),
        "additional_content": [],
        "additional_attributes": [],
        **row,
    }


#: Set while :func:`placed_rows` / :func:`placed_view` build what a reader
#: and a request are shown: a call with unusable arguments is shown as
#: stored (:func:`as_stored_call`). Every other reader keeps reading
#: such a call as ``{}`` (and refuses to run it).
_PLACING: ContextVar[bool] = ContextVar("_PLACING", default=False)


#: How unusable arguments are STORED and shown (G-387 round 18, thr-0055;
#: the reference core's ``ToolCall::UNUSABLE_ARGUMENTS_RECORD``, spelled the
#: same): a text no JSON reader accepts, repaired or not, beside
#: ``arguments_malformed: true``. The model's own text is never kept, and the
#: record fails closed if it is ever read back into a call.
UNUSABLE_ARGUMENTS_RECORD = "]"


def malformed_arguments(call: Mapping[str, Any]) -> bool:
    """Whether a stored call's arguments are unusable: flagged
    ``arguments_malformed`` (whatever arguments it carries, as core reads
    such a record), or not readable as a map of named values."""
    return (
        call.get("arguments_malformed") is True or usable_arguments(call.get("arguments")) is None
    )


def as_stored_call(call: dict[str, Any]) -> dict[str, Any]:
    """``call`` (an ``assistant_row`` call whose arguments are unusable) as
    it is stored and shown: :data:`UNUSABLE_ARGUMENTS_RECORD` and
    ``arguments_malformed``, in the reference's key order. A client must not
    send such a call as it is."""
    shown: dict[str, Any] = {}
    for key, value in call.items():
        if key == "arguments":
            shown["arguments"] = UNUSABLE_ARGUMENTS_RECORD
            shown["arguments_malformed"] = True
        elif key != "arguments_malformed":
            shown[key] = value
    return shown


def _placed(rows: Sequence[Mapping[str, Any]], open_tail: bool) -> list[dict[str, Any]]:
    if not _PLACING.get():
        placing = _PLACING.set(True)
        try:
            return _placed(rows, open_tail)
        finally:
            _PLACING.reset(placing)
    # A host's exact copy of a call is no call (G-418), for every reader
    # below as for the replay; :meth:`Thread.rows` already reads it so.
    rows = without_copied_calls(rows)
    placed: list[Mapping[str, Any]] = []
    # Every approval id a row before this one asked for, folded as the rows
    # go by (G-387 round 16: one pass, never a rescan per row).
    before: set[str] = set()
    for row in _replayed_rows(rows, open_tail):
        original = row
        if row.get("type") == "assistant" and isinstance(row.get("tool_approval_requests"), list):
            if not is_tool_step(row):
                row = {**row, "tool_approval_requests": []}
            else:
                row = {
                    **row,
                    "tool_approval_requests": [
                        request
                        for request in row["tool_approval_requests"]
                        if not isinstance(request, dict) or request.get("approval_id") not in before
                    ],
                }
        before |= _asks(original)
        placed.append(row)
    return _as_decided(_folded(_assigned(_provider_items(placed)), assigned=True), rows)


def _assigned(placed: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The placed rows with each step's results cut to what is SENT (G-387
    round 18, A3: one assignment for readers and for what is sent): every
    result in a step's segment is given the call every reader gives it
    (:func:`call_results`' per-row rule, carried across the segment's result
    rows), and only the FIRST result per call is kept, with that call's ids.
    A result whose call already has one (a repeated result), or that answers
    no call of the step, is not sent; it stays stored. Results before any
    step are left as they are."""
    out: list[Mapping[str, Any]] = []
    step: list[dict[str, Any]] | None = None
    matched: dict[int, dict[str, Any]] = {}
    # By out index, each kept result's tool name AS STORED, and its step.
    names: dict[int, list[str]] = {}
    steps: dict[int, list[dict[str, Any]]] = {}
    for row in placed:
        if row.get("type") == "assistant" and is_tool_step(row):
            normalised = _normalise(row, [])
            step = normalised["tool_calls"] if normalised is not None else None
            matched = {}
            out.append(row)
            continue
        raw = row.get("tool_results")
        if step is None or row.get("type") != "tool_result" or not isinstance(raw, list):
            out.append(row)
            continue
        normalised = _normalise(row, [])
        entries = normalised["tool_results"] if normalised is not None else []
        kept: list[Any] = []
        stored_names: list[str] = []
        assigned = _assign_row(step, entries, matched)
        for stored, entry, at in zip(_dicts(raw), entries, assigned, strict=True):
            if at is None or at in matched:
                continue
            matched[at] = entry
            stored_names.append(
                stored["tool_name"] if isinstance(stored.get("tool_name"), str) else ""
            )
            call = step[at]
            # Sent as its call's: the call's ids AND its tool name (G-387
            # round 18, A11), so a result the id-only last resort paired is
            # paired right by a provider that pairs by name too.
            kept.append(
                {
                    **stored,
                    "tool_call_id": _text(call.get("id")),
                    "tool_name": _text(call.get("name")),
                    "tool_call_result_id": _nullable_text(call.get("result_id")),
                }
            )
        names[len(out)] = stored_names
        steps[len(out)] = step
        out.append({**row, "tool_results": kept})
    return _runs_in_call_order(out, names, steps)


#: The rows one fold merges into one result row: results and decisions, with
#: a 0.1.0 approval request row (no row of its own once read) between them.
_RUN_MEMBERS = ("tool_result", "tool_approval_response")
_RUN_TRANSPARENT = ("tool_approval_request",)


def _runs_in_call_order(
    out: list[Mapping[str, Any]],
    names: Mapping[int, list[str]],
    steps: Mapping[int, list[dict[str, Any]]],
) -> list[Mapping[str, Any]]:
    """Each run of result rows the fold merges (:func:`_folded`) with its
    step's results in call order (:func:`_call_order`), by the tool names the
    results were STORED with. A reordered run carries all its results on its
    first result row, which the fold keeps first. A run holding a result row
    the assignment did not cut (a 0.1.0 row) keeps its row order."""
    at = 0
    while at < len(out):
        if out[at].get("type") not in _RUN_MEMBERS:
            at += 1
            continue
        members: list[int] = []
        plain = True
        end = at
        while end < len(out):
            kind = out[end].get("type")
            if kind in _RUN_TRANSPARENT:
                end += 1
                continue
            if kind not in _RUN_MEMBERS:
                break
            if end in names:
                members.append(end)
            elif kind == "tool_result":
                plain = False
            end += 1
        if plain and members:
            entries = [entry for m in members for entry in out[m]["tool_results"]]
            stored = [name for m in members for name in names[m]]
            order = _call_order(steps[members[0]], entries, stored)
            if order is not None:
                out[members[0]] = {
                    **out[members[0]],
                    "tool_results": [entries[k] for k in order],
                }
                for m in members[1:]:
                    out[m] = {**out[m], "tool_results": []}
        at = end
    return out


def _call_order(
    calls: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    stored: Sequence[str],
) -> list[int] | None:
    """The order to send one step's ``results`` in, by index, or None to keep
    their row order (reorder rule v2, the same in every language).

    Only a step whose call ids repeat is reordered. A result whose id has one
    call in the step goes to that call. Where the id repeats, the results
    with that id and the tool name they were STORED with (``stored``; ``""``
    for none) fill the step's calls with that id and name in row order. A
    result is unplaceable when its id repeats and it has no name, when no
    call has its id, or when its (id, name) group has more results than
    calls; then the whole step keeps its row order. The sort is stable, and
    arguments never decide it. The wire pairing then pairs in order and
    refuses any contradiction (:mod:`prism_harness.wire_ids`)."""
    ids = [_text(call.get("id")) for call in calls]
    if len(set(ids)) == len(ids):
        return None
    filled: dict[tuple[str, str | None], int] = {}
    places: list[int] = []
    for result, name in zip(results, stored, strict=True):
        wanted = _text(result.get("tool_call_id"))
        with_id = [i for i, id_ in enumerate(ids) if id_ == wanted]
        if not with_id or (len(with_id) > 1 and name == ""):
            return None
        group = (
            with_id
            if len(with_id) == 1
            else [i for i in with_id if _text(calls[i].get("name")) == name]
        )
        key = (wanted, None if len(with_id) == 1 else name)
        taken = filled.get(key, 0)
        if taken >= len(group):
            return None
        filled[key] = taken + 1
        places.append(group[taken])
    order = sorted(range(len(places)), key=lambda k: (places[k], k))
    return None if order == list(range(len(places))) else order


def results_in_call_order(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The reorder alone (:func:`_call_order`) over rows as given, by the
    tool names the rows carry: what the shared wire-id vectors pin, before
    the wire ids. A step is a row with calls and every tool result row after
    it up to the next row with calls; its results are placed together across
    all of those rows, then given back to the rows in the places they held,
    each row keeping its number of results. The rows given are never
    modified."""
    out: list[dict[str, Any]] = [dict(row) for row in rows]
    step: list[dict[str, Any]] | None = None
    members: list[int] = []

    def place() -> None:
        if step is None or not members:
            return
        listed = [out[m]["tool_results"] for m in members]
        entries = [entry for results in listed for entry in _dicts(results)]
        if len(entries) != sum(len(results) for results in listed):
            return
        stored = [e["tool_name"] if isinstance(e.get("tool_name"), str) else "" for e in entries]
        order = _call_order(step, entries, stored)
        if order is None:
            return
        placed = [entries[k] for k in order]
        at = 0
        for m, results in zip(members, listed, strict=True):
            out[m] = {**out[m], "tool_results": placed[at : at + len(results)]}
            at += len(results)

    for index, row in enumerate(rows):
        listed = row.get("tool_calls")
        if row.get("type") == "assistant" and isinstance(listed, list) and listed:
            place()
            step, members = _dicts(listed), []
            continue
        if row.get("type") == "tool_result" and isinstance(row.get("tool_results"), list):
            members.append(index)
    place()
    return out


def without_copied_calls(rows: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    """The rows with every HOST call that is a copy removed (G-418; the PHP
    reference's ``ProviderItems::withoutCopiedCalls()``, applied before every
    reader and the replay).

    A host assistant row's tool call is a COPY when an EARLIER assistant row
    (the runtime's or a host's; never a later row) carries a call with the
    same non-empty id, the same tool name and the same canonical arguments,
    whether that earlier call is still open or already answered: sent again,
    its id would appear twice, and a provider that requires unique ids
    refuses every later request of the session. A call reusing an id with
    another tool or other arguments is always another call (G-392); two
    identical calls in ONE row are both calls (a row's keys count only after
    it). The runtime's own rows are never copies.

    A copy is removed from the row's ``tool_calls`` (the row keeps the
    rest); every approval request naming its id and no kept call goes too;
    and the row's ``output_items`` and ``content_blocks`` go (no longer its
    own). A row left with no call is no row at all when it has no text, or
    when it re-carries an approval id or a provider item id an earlier row
    carries (a copy of that whole row): it neither ends a paused step nor is
    sent. (It is kept in place emptied, so the rows match the stored entries
    index for index.) One left with its own text only is a text row, not a
    step. Results
    after it belong to the step before it, where the fold answers each call
    once. Unchanged rows are the same objects."""
    carried: dict[tuple[str, str, str], int] = {}
    asked_ids: set[str] = set()
    item_ids: set[str] = set()
    out: list[Mapping[str, Any]] = []
    any_changed = False
    for row in rows:
        listed = row.get("tool_calls")
        if row.get("type") != "assistant" or not isinstance(listed, list):
            out.append(row)
            continue
        extra = row.get("additional_content")
        content = extra if isinstance(extra, dict) else {}
        asked = [
            _scalar(request.get("approval_id"))
            for request in _dicts(row.get("tool_approval_requests"))
            if _is_scalar(request.get("approval_id"))
        ]
        items = _content_ids(content)
        copies_state = any(a in asked_ids for a in asked) or any(i in item_ids for i in items)
        harness = row.get(HARNESS) is True
        kept: list[Any] = []
        dropped: list[str] = []
        own: dict[tuple[str, str, str], int] = {}
        for call in listed:
            key = _copy_key(call)
            if not harness and key is not None and key in carried:
                dropped.append(key[0])
                continue
            if key is not None:
                own[key] = own.get(key, 0) + 1
            kept.append(call)
        for key, count in own.items():
            carried[key] = carried.get(key, 0) + count
        asked_ids.update(asked)
        item_ids.update(items)
        if not dropped:
            out.append(row)
            continue
        any_changed = True
        text = row["content"] if isinstance(row.get("content"), str) else ""
        whole_copy = not kept and (copies_state or text.strip() == "")
        kept_ids = {_text(call.get("id")) for call in kept if isinstance(call, dict)}
        changed: dict[str, Any] = {**row, "tool_calls": kept}
        requests = row.get("tool_approval_requests")
        if isinstance(requests, list):
            changed["tool_approval_requests"] = [
                request
                for request in requests
                if not (
                    isinstance(request, dict)
                    and _is_scalar(request.get("tool_call_id"))
                    and _scalar(request.get("tool_call_id")) in dropped
                    and _scalar(request.get("tool_call_id")) not in kept_ids
                )
            ]
        if isinstance(extra, dict):
            changed["additional_content"] = {
                key: value
                for key, value in extra.items()
                if key not in ("output_items", "content_blocks")
            }
        if whole_copy:
            # Nothing but a copy: no row. It stays in place as the inert
            # :data:`COPIED_ROW` (no call, no text, no request, no turn), so
            # the rows still match the stored entries index for index: no
            # reader counts it (a row that is not a turn is skipped, as a
            # system note is), no write is superseded by it, and it is never
            # sent (:func:`_provider_items`).
            out.append({"type": COPIED_ROW})
            continue
        out.append(changed)
    return out if any_changed else rows


#: The type a host row that is nothing but a copy reads as
#: (:func:`without_copied_calls`): no row for any reader, never sent.
COPIED_ROW = "harness_copied_row"


def as_ran(row: dict[str, Any]) -> dict[str, Any]:
    """An assistant row as it is STORED: each call as what ran, in the row
    and in its tool-call items (G-387 round 18, thr-0056 and G-494; the PHP
    reference's ``UnusableArguments::sealed``).

    A call whose arguments are usable is stored with the decoded canonical
    object (``""``, ``null``, ``[]``, ``{}`` and ``0`` are ``{}``); one
    whose arguments are not is stored as :data:`UNUSABLE_ARGUMENTS_RECORD`,
    flagged ``arguments_malformed``. No raw argument text is kept.

    The row's provider-native lists (``output_items``, ``content_blocks``,
    ``tool_calls``) are sealed by TYPE and IDENTITY, never by value. The
    tool-call items are an OpenAI ``function_call`` (``arguments``), an
    Anthropic ``tool_use`` (``input``, ``partial_json``) and a Chat
    Completions ``function`` entry, each with a nested ``function.arguments``
    read too; a field holding ``null`` is left alone. An item belongs to the
    call its provider ties it to (:func:`_owner`). A field a provider reads
    the call from (an item's own fields; the nested one only on a Chat
    Completions entry) that carries arguments that cannot be used marks its
    call too. Each field then takes what ran in the form the provider
    carries it: the canonical JSON text (:func:`arguments_as_json`) where it
    held a string, the object otherwise, the marker for a marked call; a
    field of an item naming no call is sealed from its own value the same
    way. Every argument-carrying field of a tool-call item is sealed
    (``arguments``, ``input``, ``partial_json``, ``function.arguments``),
    not only the ones its type is read from. Identity beats the type label
    for a malformed call: any item of those lists whose ``id`` or
    ``call_id`` names such a call, whatever its type, has every such field
    sealed to the marker. Every other item and value, a free-text custom tool
    input naming no call or an unrelated ``{}`` included, is kept exactly.
    The refused calls are closed over the items, fail closed: an item of any
    type whose ``id`` or ``call_id`` names a refused call, or that carries a
    deciding field that cannot be used (the marker included), refuses every
    call it names, until nothing changes. So sealing a sealed row changes
    nothing, and the order of items or calls never does.
    Any other row unchanged."""
    if row.get("type") != "assistant":
        return row
    listed = row.get("tool_calls")
    if not isinstance(listed, list):
        return row
    calls = [call if isinstance(call, dict) else {} for call in listed]
    extra = row.get("additional_content")
    content: dict[str, Any] = dict(extra) if isinstance(extra, dict) else {}

    # Each call item's fields, the call each belongs to, and whether a field
    # the call is read from carries arguments that cannot be used.
    slots: list[tuple[str, int, tuple[str, ...], int | None, Any]] = []
    # Every other item of the lists: sealed only if it names a call that
    # turns out malformed (identity beats the type label, round 18).
    others: list[tuple[str, int, dict[str, Any]]] = []
    claimed: set[int] = set()
    # Every item of the lists, and whether it carries a deciding field that
    # cannot be used.
    naming: list[tuple[dict[str, Any], bool, int | None]] = []
    # Where calls share an identity, each call item goes with the call whose
    # arguments are its own; such an item names that call alone.
    pinned = _pinned_items(content, calls)
    claimed.update(pinned.values())
    for name in _ITEM_LISTS:
        items = content.get(name)
        if not isinstance(items, list):
            continue
        for at, item in enumerate(items):
            kind = item.get("type") if isinstance(item, dict) else None
            if not isinstance(item, dict):
                continue
            if not isinstance(kind, str) or kind not in _CALL_ITEMS:
                others.append((name, at, item))
                naming.append((item, False, None))
                continue
            pin = pinned.get((name, at))
            owner = pin if pin is not None else _owner(item, kind, calls, claimed)
            # Every argument-carrying field of a tool-call item is sealed;
            # only the ones its type is read from decide the call.
            fields: list[tuple[tuple[str, ...], Any, bool]] = [
                ((field,), item[field], field in _CALL_ITEMS[kind])
                for field in _ARGUMENT_FIELDS
                if item.get(field) is not None
            ]
            function = item.get("function")
            if isinstance(function, dict) and function.get("arguments") is not None:
                # A Chat Completions entry's call is read from here; on any
                # other item it is a copy, never what decides the call.
                fields.append(
                    (("function", "arguments"), function["arguments"], kind == "function")
                )
            bad = False
            for path, value, decides in fields:
                # A deciding field that cannot be used (the seal's own marker
                # included) refuses every call the item names (below).
                if decides and usable_arguments(value) is None:
                    bad = True
                slots.append((name, at, path, owner, value))
            naming.append((item, bad, pin))

    # The refused calls, closed over the items (fail closed): a call whose
    # own arguments cannot be used, then, until nothing changes, every call
    # named by an item that names a refused call or carries a deciding field
    # that cannot be used. An item naming a usable call and a refused one
    # refuses both, so a sealed row seals to itself and the outcome never
    # depends on the order of items or calls.
    refused = {k for k, call in enumerate(calls) if _unusable_in_itself(call)}
    names = [
        (
            {pin}
            if pin is not None
            else {
                k
                for identity in _identities(item)
                for k, call in enumerate(calls)
                if identity in (call.get("id"), call.get("result_id"))
            },
            bad,
        )
        for item, bad, pin in naming
    ]
    grown = True
    while grown:
        grown = False
        for named, bad in names:
            if (bad or named & refused) and not named <= refused:
                refused |= named
                grown = True

    stored: list[Any] = []
    ran: list[Any] = []
    for k, (given, call) in enumerate(zip(listed, calls, strict=True)):
        if not isinstance(given, dict):
            stored.append(given)
            ran.append(None)
            continue
        usable = None if k in refused else usable_arguments(call.get("arguments"))
        if usable is None:
            stored.append(as_stored_call(call))
        else:
            stored.append({**call, "arguments": usable})
        ran.append(usable)

    marked = {
        identity
        for call, what in zip(calls, ran, strict=True)
        if what is None
        for identity in (call.get("id"), call.get("result_id"))
        if isinstance(identity, str) and identity != ""
    }
    # Identity beats ownership for a malformed call: a call item whose id or
    # call_id names one, either way round (its id the call's result id, its
    # call_id the call's id), is sealed even when no call owns it or a usable
    # call does. Ownership itself is never crossed.
    slots = [
        (name, at, path, -1, value)
        if (name, at) not in pinned
        and any(identity in marked for identity in _identities(content[name][at]))
        else (name, at, path, owner, value)
        for name, at, path, owner, value in slots
    ]
    for name, at, item in others:
        if not any(identity in marked for identity in _identities(item)):
            continue  # a separate item (a custom tool's free text, say): as it came
        for field in _ARGUMENT_FIELDS:
            if item.get(field) is not None:
                slots.append((name, at, (field,), -1, item[field]))
        function = item.get("function")
        if isinstance(function, dict) and function.get("arguments") is not None:
            slots.append((name, at, ("function", "arguments"), -1, function["arguments"]))

    sealed_lists: dict[str, list[Any]] = {}
    for name, at, path, owner, value in slots:
        # -1: an item that names a malformed call, whatever its type.
        what = None if owner == -1 else ran[owner] if owner is not None else usable_arguments(value)
        if what is None:
            form: Any = UNUSABLE_ARGUMENTS_RECORD
        elif isinstance(value, str):
            form = arguments_as_json(what)
        else:
            form = what
        items = sealed_lists.setdefault(name, list(content[name]))
        item = dict(items[at])
        if len(path) == 1:
            item[path[0]] = form
        else:
            item[path[0]] = {**item[path[0]], path[1]: form}
        items[at] = item
    sealed = {**row, "tool_calls": stored}
    if sealed_lists:
        sealed["additional_content"] = {**content, **sealed_lists}
    return sealed


#: The provider-native lists of a row's additional content.
_ITEM_LISTS = ("output_items", "content_blocks", "tool_calls")

#: Every field of an item that can carry a call's arguments (a nested
#: ``function.arguments`` besides).
_ARGUMENT_FIELDS = ("arguments", "input", "partial_json")

#: The tool-call item types, with their own argument fields (a nested
#: ``function.arguments`` is read on every one).
_CALL_ITEMS: dict[str, tuple[str, ...]] = {
    "function_call": ("arguments",),
    "tool_use": ("input", "partial_json"),
    "function": (),
}


def _pinned_items(
    content: Mapping[str, Any], calls: list[dict[str, Any]]
) -> dict[tuple[str, int], int]:
    """The call items one of whose identities names every call the item
    names, more than one (calls that share it), each with the call it goes
    with: the first such call, not yet taken, whose arguments
    are the item's own (both usable and equal as canonical JSON, or both
    unusable: such a call is stored as the marker, its item too, whichever it
    takes). An item that matches none is left out, and names every call its
    identity names."""
    pinned: dict[tuple[str, int], int] = {}
    for name in _ITEM_LISTS:
        items = content.get(name)
        if not isinstance(items, list):
            continue
        for at, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if not isinstance(kind, str) or kind not in _CALL_ITEMS:
                continue
            named = [
                k
                for k, call in enumerate(calls)
                if any(
                    identity in (call.get("id"), call.get("result_id"))
                    for identity in _identities(item)
                )
            ]
            # Only calls that share one identity the item names: an item
            # whose identities name different calls ties them (fail closed).
            if len(named) < 2 or not any(
                all(identity in (calls[k].get("id"), calls[k].get("result_id")) for k in named)
                for identity in _identities(item)
            ):
                continue
            value = _deciding_value(item, kind)
            match = next(
                (k for k in named if k not in pinned.values() and _same_arguments(value, calls[k])),
                None,
            )
            if match is not None:
                pinned[(name, at)] = match
    return pinned


def _deciding_value(item: Mapping[str, Any], kind: str) -> Any:
    """The field a provider reads an item's call from (its first present
    one), or None."""
    for field in _CALL_ITEMS[kind]:
        if item.get(field) is not None:
            return item[field]
    function = item.get("function")
    if isinstance(function, dict):
        return function.get("arguments")
    return None


def _same_arguments(value: Any, call: Mapping[str, Any]) -> bool:
    """Whether an item's arguments are its call's own: both usable and the
    same canonical JSON, or both unusable."""
    if value is None:
        return False
    item_ran = usable_arguments(value)
    call_ran = None if _unusable_in_itself(call) else usable_arguments(call.get("arguments"))
    if item_ran is not None and call_ran is not None:
        return _canonical(item_ran) == _canonical(call_ran)
    return item_ran is None and call_ran is None


def _owner(
    item: Mapping[str, Any], kind: str, calls: list[dict[str, Any]], claimed: set[int]
) -> int | None:
    """The call an item belongs to, tied the way its provider ties them: a
    Responses item by ``call_id`` (the call's result id), then by ``id``; an
    Anthropic block or a Chat Completions entry by ``id``. When calls repeat
    an identity, each item takes the first such call no earlier item took
    (all taken: the first)."""
    keys = (("call_id", "result_id"), ("id", "id")) if kind == "function_call" else (("id", "id"),)
    for field, of in keys:
        name = item.get(field)
        if not isinstance(name, str) or name == "":
            continue
        first: int | None = None
        for k, call in enumerate(calls):
            if call.get(of) != name:
                continue
            if first is None:
                first = k
            if k not in claimed:
                claimed.add(k)
                return k
        if first is not None:
            return first
    return None


def _unusable_in_itself(call: Mapping[str, Any]) -> bool:
    """Whether a call's own arguments (or its own flag) say it cannot run,
    whatever any provider item carries."""
    return (
        call.get("arguments_malformed") is True or usable_arguments(call.get("arguments")) is None
    )


def _identities(item: Mapping[str, Any]) -> list[str]:
    """Every identity an item names that a call could be keyed by."""
    return [
        item[field]
        for field in ("id", "call_id")
        if isinstance(item.get(field), str) and item[field] != ""
    ]


#: The key on a parked step's row listing the calls whose tool no source
#: supplied when the step parked (G-387 round 18, G-493): ``{"tool_call_id",
#: "approval_id"}`` entries, keyed by identity and never by position, so a
#: copy dropped from the step's reading never shifts one onto another call.
#: Written only by the harness, with the park row; a host's value is replaced.
UNSUPPLIED_AT_PARK = "harness_unsupplied"

#: What :func:`unsupplied_at_park` reads a flag that is not a list of entries
#: as: every call unsupplied (fail closed).
EVERY_CALL_UNSUPPLIED = "every_call"


def unsupplied_at_park(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str | None]] | str | None:
    """The calls of the paused step whose tool no source supplied when it
    parked, as ``(call id, approval id or None)``: None for a step stored
    without the record (an earlier build: judged by the offer at the resume),
    :data:`EVERY_CALL_UNSUPPLIED` for a record that cannot be read.

    The record is read on THE paused step's own stored row, the one
    :func:`requested_step` selects (never a row found by its approval ids,
    which a later copy of the step shares), its requests the objects among
    them as every reader takes them."""
    at = requested_step(rows)
    if at is None:
        return None
    stored = rows[at]
    requests = _dicts(stored.get("tool_approval_requests"))
    if not requests or UNSUPPLIED_AT_PARK not in stored:
        return None
    flag = stored[UNSUPPLIED_AT_PARK]
    if not isinstance(flag, list):
        return EVERY_CALL_UNSUPPLIED
    # As the PHP reference reads it (``UnsuppliedAtPark::named``): an entry
    # must name a call of the step as read, and its approval, when not null,
    # must be one asked for that call; any entry that does not fails closed.
    calls = {call.get("id") for call in step_calls(stored) if isinstance(call.get("id"), str)}
    asked: dict[str, set[str]] = {}
    for request in requests:
        if (
            isinstance(request, dict)
            and isinstance(request.get("approval_id"), str)
            and isinstance(request.get("tool_call_id"), str)
        ):
            asked.setdefault(request["approval_id"], set()).add(request["tool_call_id"])
    entries: list[tuple[str, str | None]] = []
    for entry in flag:
        if not isinstance(entry, dict) or "approval_id" not in entry:
            return EVERY_CALL_UNSUPPLIED
        call, approval = entry.get("tool_call_id"), entry["approval_id"]
        if not isinstance(call, str) or call not in calls:
            return EVERY_CALL_UNSUPPLIED
        if approval is not None and (
            not isinstance(approval, str) or call not in asked.get(approval, set())
        ):
            return EVERY_CALL_UNSUPPLIED
        entries.append((call, approval))
    return entries


def park_record_contradicts(rows: Sequence[Mapping[str, Any]], names: Collection[str]) -> bool:
    """Whether the paused step's record of unsupplied calls leaves out a call
    whose tool is outside ``names``, the tool names its own row recorded it
    offered: the writer records every such call, so a record that does not
    was not written by it."""
    at = requested_step(rows)
    parked = unsupplied_at_park(rows)
    if at is None or not isinstance(parked, list):
        return False
    recorded = {call_id for call_id, _ in parked}
    return any(
        call.get("name") not in names and call.get("id") not in recorded
        for call in step_calls(rows[at])
    )


def is_only_a_copy(rows: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> bool:
    """Whether ``row``, stored now after ``rows`` (both as read), would be read
    as NO row: a host assistant row whose every call is a copy
    (:func:`without_copied_calls`) and that keeps no text of its own (the PHP
    reference's ``Thread::isOnlyACopy()``)."""
    if row.get("type") != "assistant" or not _dicts(row.get("tool_calls")):
        return False
    return without_copied_calls([*rows, row])[-1].get("type") == COPIED_ROW


def _copy_key(call: object) -> tuple[str, str, str] | None:
    """A stored call's identity as a copy is judged: id, tool name and
    canonical arguments; None for no id.

    A JSON string that decodes to an object or a list IS that value (keyed
    and replayed alike). Any other stored value (a string that does not
    decode, or decodes to a scalar; a number; a boolean) is keyed by a
    marker and its RAW value, never as ``{}``, so two different raw values
    never share a key (coordinator ruling, round 18). No arguments (absent,
    ``null``, an empty string, an empty list) key as ``{}``.

    Arguments core would RUN key as what it runs them with (round 18,
    thr-0065): an earlier build's raw ``"0"`` or ``"null"`` is ``{}``, like
    the ``{}`` a later row stores for it. Only text core refuses is keyed by
    the rules above."""
    if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
        return None
    name = call["name"] if isinstance(call.get("name"), str) else ""
    raw = call.get("arguments")
    ran = None if call.get("arguments_malformed") is True else usable_arguments(raw)
    if ran is not None:
        return (call["id"], name, _canonical(ran))
    arguments: object = raw
    if raw == "":
        arguments = {}  # no arguments (coordinator ruling, round 18)
    elif isinstance(raw, str):
        try:
            arguments = json.loads(raw)
        except ValueError:
            arguments = None
        if not isinstance(arguments, (dict, list)):
            return (call["id"], name, _RAW_ARGUMENTS + json.dumps(raw))
    elif raw is None or raw == []:
        arguments = {}
    elif not isinstance(raw, (dict, list)):
        return (call["id"], name, _RAW_ARGUMENTS + json.dumps(raw))
    return (call["id"], name, _canonical(arguments))


#: The marker a call key gives arguments that are no object or list: never a
#: canonical JSON text (which starts with ``{`` or ``[``).
_RAW_ARGUMENTS = "raw:"


def _provider_items(placed: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The last pass of the replay, on the rows in the order they are sent
    (G-387 round 18, the PHP reference's ``ProviderItems::ofHostRows()``). A
    row the runtime wrote (read with :data:`HARNESS` set: the one trust
    signal) is sent as stored, byte for byte; a host's row keeps only its OWN
    provider content (G-415, carried from 0.5.4:
    :func:`_own_provider_content`), and none whose item id was already sent
    by a harness row or an earlier host row (G-418: a copied text row's
    message id, say). Its calls were settled by :func:`without_copied_calls`.
    A host row left with no call and no text is not sent."""
    seen: set[str] = set()
    for row in placed:
        if row.get("type") == "assistant" and row.get(HARNESS) is True:
            seen.update(_item_ids(row))
    out: list[Mapping[str, Any]] = []
    for row in placed:
        if row.get("type") == COPIED_ROW:
            continue  # nothing but a copy: no row, never sent
        if row.get("type") != "assistant" or row.get(HARNESS) is True:
            out.append(row)
            continue
        sent = _own_provider_content(row)
        content = dict(sent["additional_content"])
        if any(i in seen for i in _content_ids(content)):
            content.pop("output_items", None)
            content.pop("content_blocks", None)
        sent["additional_content"] = content
        seen.update(_item_ids(sent))
        text = sent["content"] if isinstance(sent.get("content"), str) else ""
        listed = sent.get("tool_calls")
        if not (isinstance(listed, list) and listed) and text == "":
            # Nothing of its own left to send (a copy with no call of its own).
            continue
        out.append(sent)
    return out


#: Provider-native keys a client replays that cannot be checked against the
#: row's text and tool calls: reasoning (G-415).
_REASONING_KEYS = ("thinking", "thinking_signature", "thinking_blocks")
_THINKING_TYPES = ("thinking", "redacted_thinking")


def _own_provider_content(row: Mapping[str, Any]) -> dict[str, Any]:
    """A host assistant row with only the provider content that is its OWN
    (G-415, the rule aligned across the three languages; the reference's
    ``ProviderItems::ownContent()``):

    - reasoning it cannot prove its own (a non-empty ``thinking``,
      ``thinking_signature`` or ``thinking_blocks``, an OpenAI ``reasoning``
      item, an Anthropic thinking block, or a call naming a reasoning id) is
      another response's: ``output_items``, ``content_blocks`` and the
      thinking keys go, and every call is sent with no reasoning id or
      summary;
    - ``output_items`` stay only when no item answers a call, the
      tool-shaped items (every ``*_call`` type) are the row's calls (id and
      name, as a multiset), and the message items' ``output_text`` is the
      row's text;
    - ``content_blocks`` stay only when no block answers a call, the
      tool-shaped blocks (every ``*tool_use`` type) of the model that served
      it (after the last ``fallback`` block) are the row's calls, and the
      text blocks are the row's text. An unknown tool-shaped item fails the
      match closed (coordinator ruling, round 18)."""
    sent = dict(row)
    extra = row.get("additional_content")
    content: dict[str, Any] = dict(extra) if isinstance(extra, dict) else {}
    calls = _dicts(row.get("tool_calls"))
    text = row["content"] if isinstance(row.get("content"), str) else ""
    if _carries_reasoning(content, calls):
        for key in ("output_items", "content_blocks", *_REASONING_KEYS):
            content.pop(key, None)
        calls = [{**call, "reasoning_id": None, "reasoning_summary": None} for call in calls]
        sent["tool_calls"] = calls
    multiset = sorted((_text(call.get("id")), _text(call.get("name"))) for call in calls)
    items = content.get("output_items")
    if isinstance(items, list) and not _output_items_own(items, multiset, text):
        content.pop("output_items")
    blocks = content.get("content_blocks")
    if isinstance(blocks, list) and not _content_blocks_own(blocks, multiset, text):
        content.pop("content_blocks")
    sent["additional_content"] = content
    return sent


def _carries_reasoning(content: Mapping[str, Any], calls: list[dict[str, Any]]) -> bool:
    if any(content.get(key) for key in _REASONING_KEYS):
        return True
    if any(item.get("type") == "reasoning" for item in _dicts(content.get("output_items"))):
        return True
    if any(block.get("type") in _THINKING_TYPES for block in _dicts(content.get("content_blocks"))):
        return True
    return any(call.get("reasoning_id") is not None for call in calls)


def _output_items_own(items: list[Any], calls: list[tuple[str, str]], text: str) -> bool:
    tools: list[tuple[str, str]] = []
    texts: list[str] = []
    for item in items:
        if not isinstance(item, dict) or item.get("type") == "function_call_output":
            return False
        if str(item.get("type", "")).endswith("_call"):
            # Every tool-shaped item counts (a custom or server tool call
            # too): one that is not the row's call fails the match closed.
            tools.append((_scalar(item.get("id")), _scalar(item.get("name"))))
        if item.get("type") == "message":
            texts.append(
                "".join(
                    _scalar(piece.get("text"))
                    for piece in _dicts(item.get("content"))
                    if piece.get("type") == "output_text" and _is_scalar(piece.get("text"))
                )
            )
    return sorted(tools) == calls and "".join(texts) == text


def _content_blocks_own(blocks: list[Any], calls: list[tuple[str, str]], text: str) -> bool:
    texts = ""
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") == "tool_result":
            return False
        if block.get("type") == "text" and _is_scalar(block.get("text")):
            texts += _scalar(block.get("text"))
    fallback = max(
        (i for i, block in enumerate(blocks) if block.get("type") == "fallback"), default=-1
    )
    tools = sorted(
        (_scalar(block.get("id")), _scalar(block.get("name")))
        for block in blocks[fallback + 1 :]
        if str(block.get("type", "")).endswith("tool_use")
    )
    return tools == calls and texts == text


def _item_ids(row: Mapping[str, Any]) -> list[str]:
    """Every provider item id an assistant row carries (G-418): its calls'
    ids, result ids and reasoning ids, and its provider content's item ids
    (an output item's ``id``, a function call item's ``call_id``, a content
    block's ``id``). Only non-empty strings are ids."""
    ids: list[str] = []
    for call in _dicts(row.get("tool_calls")):
        ids += _non_empty([call.get("id"), call.get("result_id"), call.get("reasoning_id")])
    extra = row.get("additional_content")
    ids += _content_ids(extra if isinstance(extra, Mapping) else {})
    return list(dict.fromkeys(ids))


def _content_ids(content: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for item in _dicts(content.get("output_items")):
        ids += _non_empty(
            [
                item.get("id"),
                item.get("call_id") if str(item.get("type", "")).endswith("_call") else None,
            ]
        )
    for block in _dicts(content.get("content_blocks")):
        ids += _non_empty([block.get("id")])
    return ids


def _non_empty(values: list[object]) -> list[str]:
    return [value for value in values if isinstance(value, str) and value]


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, float, bool))


def _scalar(value: object) -> str:
    """PHP's ``(string)`` of a scalar ("" for anything else)."""
    if isinstance(value, bool):
        return "1" if value else ""
    if isinstance(value, (str, int)):
        return str(value)
    if isinstance(value, float):
        return json.dumps(value)
    return ""


def _as_decided(
    view: list[dict[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """``view`` (folded from ``rows``) with every decision entry for an
    approval a step asked for replaced by the one that STANDS
    (:func:`standing_decisions`), and dropped when none does (every decision
    came after its call's outcome, or none in its step's own rows); an entry
    for an approval no step asked for keeps the standing rule over every row.
    A result row left with neither results nor decisions is dropped (G-387
    round 16, the reference's replay and fold)."""
    standing = standing_decisions(rows)
    asked = _step_approvals(rows)
    out: list[dict[str, Any]] = []
    for row in view:
        if row["type"] == "tool_result" and row["tool_approval_responses"]:
            decisions = [
                standing.get(decision["approval_id"], decision)
                for decision in row["tool_approval_responses"]
                if decision["approval_id"] in standing or decision["approval_id"] not in asked
            ]
            if not decisions and not row["tool_results"]:
                continue
            row = {**row, "tool_approval_responses": decisions}
        out.append(row)
    return out


def _folded(rows: Sequence[Mapping[str, Any]], assigned: bool = False) -> list[dict[str, Any]]:
    """The rows normalised, consecutive tool result rows folded into one, each
    result shown once per segment. ``assigned``: the results are already cut
    to one per call (:func:`_assigned`), so the fold and :func:`_once` keep
    every one of them (two identical calls' results share one key)."""
    view: list[dict[str, Any]] = []

    for row in rows:
        normalised = _normalise(row, view)

        if normalised is None:
            continue

        if normalised["type"] == "tool_result" and view and view[-1]["type"] == "tool_result":
            view[-1] = _fold(view[-1], normalised, assigned)
        else:
            view.append(normalised)

    return _once(view, assigned)


@_reading
def standing_decisions(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The decision that STANDS for every approval id the thread holds one
    for (G-401, decided by the owner: denial wins): the first DENIAL when any decision
    recorded for it is one, else the first approval -- counting only the
    decisions recorded while the approval's call had not been ACTED on yet
    (G-387 round 16, :func:`acted_at`): a decision recorded after its call
    started or got its outcome is not the one that stood when the call was
    resolved, so it changes no reader and never what the replay shows.

    Read only from the rows that belong to the approval's step (its segment
    and the rows a harness mark places with it; the step that FIRST asked for
    it): a decision row anywhere else decides nothing. An approval no step
    asked for reads every row."""
    acted = acted_at(rows)
    ix = _index(rows)
    asked = _step_approvals(rows)
    owned: dict[int, set[int]] = {}
    found: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        kind = row.get("type")
        if kind == "tool_result":
            responses = _dicts(row.get("tool_approval_responses"))
        elif kind == "tool_approval_response":
            responses = [dict(row)]
        else:
            continue
        for response in responses:
            approval = response.get("approval_id")
            if not isinstance(approval, str) or not _counts(acted, approval, index):
                continue
            step = asked.get(approval)
            if step is not None:
                if step not in owned:
                    owned[step] = set(ix.owned.get(step, ()))
                if index not in owned[step]:
                    continue
            current = found.get(approval)
            if current is None or (current["approved"] and response.get("approved") is not True):
                found[approval] = _decision(response)
    return found


def _step_approvals(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Every approval id a step asked for FIRST, with that step's index."""
    ix = _index(rows)
    if ix.asked_by is None:
        asked: dict[str, int] = {}
        for step in ix.steps:
            for request, _ in step_requests(rows, step):
                approval = request.get("approval_id")
                if isinstance(approval, str) and approval:
                    asked.setdefault(approval, step)
        ix.asked_by = asked
    return ix.asked_by


@_reading
def acted_at(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Where each approval's call was first ACTED on (G-387 round 16), by
    approval id: the index of the first row its step owns that holds the
    call's started row or its first result (its outcome). The approval's
    call is the one its own request names in the step that FIRST asked for
    it (:func:`step_requests`), paired exactly as the resolver pairs it. An
    approval whose call has neither, or that names no call, is absent.

    THE rule for which decisions count: one recorded at a row AFTER that
    index does not (a decision in the same row as the outcome does: the
    resolution row restates the decisions it acted on)."""
    ix = _index(rows)
    if ix.acted is not None:
        return ix.acted
    acted: dict[str, int] = {}
    for step in ix.steps:
        pairs = step_requests(rows, step)
        if not pairs:
            continue
        calls = step_calls(rows[step])
        first: dict[int, int] = dict(ix.started_at.get(step, {}))
        if step not in ix.started:
            started_calls(rows, step)
            first = dict(ix.started_at.get(step, {}))
        matched: dict[int, dict[str, Any]] = {}
        for index in ix.owned.get(step, []):
            row = rows[index]
            if row.get("type") != "tool_result":
                continue
            normalised = _normalise(row, [])
            if normalised is None:
                continue
            entries = normalised["tool_results"]
            for entry, call in zip(entries, _assign_row(calls, entries, matched), strict=True):
                if call is None:
                    continue
                if call not in matched:
                    matched[call] = entry
                    first[call] = min(first.get(call, index), index)
        for request, call in pairs:
            approval = request.get("approval_id")
            if isinstance(approval, str) and call is not None and call in first:
                acted.setdefault(approval, first[call])
    ix.acted = acted
    return acted


def _counts(acted: Mapping[str, int], approval: str, index: int) -> bool:
    """Whether a decision for ``approval`` recorded at row ``index`` counts:
    its call had not been acted on before that row (:func:`acted_at`)."""
    at = acted.get(approval)
    return at is None or index <= at


def _replayed_rows(
    rows: Sequence[Mapping[str, Any]], open_tail: bool = False
) -> list[Mapping[str, Any]]:
    """The stored rows in the order a provider is shown them (G-387 round
    15): a started row is never replayed; every result row a step owns is
    replayed in THAT step's result run, directly after the step, past any
    other row written in between (G-387 round 17): its segment's result rows
    in stored order, then the harness rows whose HONOURED mark names the
    step; and a started call with no result is given ONE result there,
    :data:`INTERRUPTED_RESULT`, after those rows. A 0.5.x
    :data:`REPLACED_STEP` row (or one main writes for such a thread) is
    moved to the step it names the same way (G-387 round 16): written after
    a later step, it would otherwise replay in that step's segment, under
    calls it does not answer."""
    ix = _index(rows)
    skip: set[int] = set()
    started: set[int] = set()
    for index in range(len(rows)):
        step = ix.marked[index]
        if step is None or step not in ix.owned or step >= index:
            continue
        skip.add(index)
        if STARTED in rows[index]:
            started.add(step)
    synthesised: dict[int, dict[int, str]] = {}
    for step in started:
        for call in in_progress_calls(rows, step):
            synthesised.setdefault(step, {})[call] = INTERRUPTED_RESULT
    # UPGRADE (item 9): a step that is not the paused step whose requested
    # call has no outcome (a thread an older version wrote, which never
    # denied it) is replayed with the replaced result for it.
    paused = requested_step(rows)
    for step in ix.steps:
        if step == paused or (open_tail and step == len(rows) - 1):
            # The paused step is answered by its resolution; a step at the
            # tail, for a reader, by nothing yet (every request answers it).
            continue
        calls = step_calls(rows[step])
        done = set(call_results(calls, owned_rows(rows, step)))
        busy = set(started_calls(rows, step))
        for _, asked in step_requests(rows, step):
            if asked is not None and asked not in done and asked not in busy:
                synthesised.setdefault(step, {})[asked] = SUPERSEDED_RESULT
        # EVERY other call of a step no longer paused that has no outcome
        # (G-387 round 16): it may have run (an ungated call whose results
        # row never landed, a host's step), so it reads interrupted, and no
        # provider request ever carries a tool call without a result.
        for call in range(len(calls)):
            if call not in done and call not in synthesised.get(step, {}):
                synthesised.setdefault(step, {})[call] = INTERRUPTED_RESULT
    synthesised_rows: dict[int, list[Mapping[str, Any]]] = {}
    for step, texts in synthesised.items():
        calls = step_calls(rows[step])
        synthesised_rows.setdefault(step, []).append(
            tool_result_row(
                [
                    {
                        "tool_call_id": _text(calls[call].get("id")),
                        "tool_name": _text(calls[call].get("name")),
                        "args": usable_arguments(calls[call].get("arguments")) or {},
                        "result": texts[call],
                        "tool_call_result_id": _nullable_text(calls[call].get("result_id")),
                        "artifacts": [],
                    }
                    for call in sorted(texts)
                ]
            )
        )
    # EACH STEP'S RESULT RUN (G-387 round 17, the PHP reference's
    # placement): every result row a step owns (by its honoured mark, or by
    # segment ownership) is replayed directly after the step, oldest first,
    # PAST any user, text, system or other row written in between (a host's
    # row or a nested send while the call ran), then the results synthesised
    # for it. The other rows of its segment follow in their stored order. A
    # provider requires the results of a step directly after it; one left
    # after a later row would leave every later request on the session with
    # a call that has no result. The fold then answers each call once
    # (:func:`_once`).
    placed: set[int] = set(skip)
    run: dict[int, list[Mapping[str, Any]]] = {}
    for step in ix.steps:
        owned = [
            index
            for index in ix.owned.get(step, [])
            if rows[index].get("type") in _RESULT_KINDS
            and not (ix.marked[index] is not None and STARTED in rows[index])
        ]
        placed.update(owned)
        run[step] = [*(rows[index] for index in owned), *synthesised_rows.get(step, [])]
    out: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows):
        if index in placed:
            continue
        out.append(row)
        if index in run:
            out.extend(run[index])
    return out


#: The stored row kinds that carry a step's results or decisions, and so
#: belong in its result run (the 0.1.0 decision row included).
_RESULT_KINDS = ("tool_result", "tool_approval_response")


def _once(view: list[dict[str, Any]], assigned: bool = False) -> list[dict[str, Any]]:
    """The folded view with each result shown once per segment (G-387 round
    14). A segment is the rows after an assistant row with tool calls, up to
    the next one. A tool result row there drops each result the segment has
    already shown (the same call id, tool name and arguments, its n-th such
    result of the row against the n shown so far) and each decision for an
    approval id already shown; a row left with neither is dropped. The
    resolution row restates the results its step already had, so with a
    host's row between them a provider would otherwise get one tool output
    twice, which some providers refuse."""
    out: list[dict[str, Any]] = []
    shown: dict[tuple[str, str, str], int] = {}
    decided: set[str] = set()
    step: list[dict[str, Any]] | None = None
    sent: set[int] = set()
    for row in view:
        if row["type"] == "assistant" and row["tool_calls"]:
            shown, decided = {}, set()
            step, sent = row["tool_calls"], set()
        if row["type"] != "tool_result":
            out.append(row)
            continue
        seen: dict[tuple[str, str, str], int] = {}
        results: list[dict[str, Any]] = []
        for entry in row["tool_results"]:
            same = (entry["tool_call_id"], entry["tool_name"], _canonical(entry["args"]))
            seen[same] = seen.get(same, 0) + 1
            if assigned or seen[same] > shown.get(same, 0):
                results.append(entry)
        decisions = [d for d in row["tool_approval_responses"] if d["approval_id"] not in decided]
        for same, count in seen.items():
            shown[same] = max(shown.get(same, 0), count)
        decided.update(d["approval_id"] for d in row["tool_approval_responses"])
        answering = _answering(results, step, sent)
        if answering is not results:
            results = answering
        elif len(results) == len(row["tool_results"]) and len(decisions) == len(
            row["tool_approval_responses"]
        ):
            out.append(row)
            continue
        if results or decisions:
            out.append(tool_result_row(results, decisions))
    return out


def _answering(
    results: list[dict[str, Any]], step: list[dict[str, Any]] | None, sent: set[int]
) -> list[dict[str, Any]]:
    """``results`` with only those that answer a call of ``step`` (its
    folded calls) the segment has not answered yet, each call once, earlier
    rows of the segment included (G-387 round 17, the reference's
    ToolResultRuns::answering()). Each is matched as every reader pairs one:
    its own call first (id, tool name and arguments), then id and tool name,
    then id. A result that answers no call (a second result for a call, or
    one naming a call the step does not have) is never sent: no provider
    accepts an output for a call that is not directly before it. It stays
    stored. A result that answers a call is sent with THAT call's ids
    (``tool_call_id``, ``tool_call_result_id``), so a result stored without
    the provider's call id is never sent with a null one. ``results`` itself
    when nothing changes; results before any step are sent as they are."""
    if step is None or not results:
        return results
    changed = False
    kept: list[dict[str, Any]] = []
    for entry in results:
        at = _answered_call(step, entry, sent)
        if at is None:
            changed = True
            continue
        sent.add(at)
        call = step[at]
        call_id, result_id = _text(call.get("id")), _nullable_text(call.get("result_id"))
        name = _text(call.get("name"))
        if (
            entry["tool_call_id"] != call_id
            or entry["tool_call_result_id"] != result_id
            or entry["tool_name"] != name
        ):
            entry = {
                **entry,
                "tool_call_id": call_id,
                "tool_name": name,
                "tool_call_result_id": result_id,
            }
            changed = True
        kept.append(entry)
    return kept if changed else results


@_reading
def approval_run_steps(rows: Sequence[Mapping[str, Any]]) -> int | None:
    """Model steps the run paused at the transcript tail has already taken.

    The LEGACY measure (G-387): read only for a root run whose paused row was
    written before ``harness_steps_used`` existed. It counts the session's own
    rows, so it never holds a subagent child's steps; the row's own count does.

    None when nothing at the tail is waiting on an approval. A run that pauses
    for a person and is resumed is the SAME run, so its step limit continues
    rather than starting again. Counted from the stored rows (one assistant row
    per model step since the turn's user row), so the count survives a reload,
    a different worker and a deploy, with no extra state.
    """
    if approval_tool_scope(rows) is None:
        return None
    steps = 0
    for row in reversed(rows):
        if row.get("type") == "user":
            break
        if row.get("type") == "assistant":
            steps += 1
    return steps


@_reading
def requested_step(rows: Sequence[Mapping[str, Any]]) -> int | None:
    """THE step a decision may apply to (G-397): the index of the stored
    assistant row whose approval requests the transcript tail is waiting on,
    or None.

    Newest first: tool result and decision rows (and any other row that is
    not a turn: a system note) are skipped; a user turn ends the search, and
    so does the first assistant row reached when it asked for nothing. Every
    reader that selects "the paused step" -- the decision checks, the
    repeated-id guard, the resolver's decisions, a runner start's
    answerability and the plan readers -- selects it with this function and
    no other rule, so a row recorded after the park can only make all of them
    see no step, never make one of them see another.

    A 0.1.0 thread kept a step's requests in rows of their own after it;
    such a row counts as the step having asked.
    """
    asked_apart = False
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        kind = row.get("type")
        if kind == "user":
            return None
        if kind == "tool_approval_request":
            asked_apart = asked_apart or bool(_dicts(row.get("approvals")))
            continue
        if kind != "assistant":
            continue
        # G-408: only a STEP (an assistant row holding an object call, the one
        # rule every reader selects steps by) can be the paused step; any
        # other assistant row, a copy whose calls are a string, a number,
        # null or strings included, asked for nothing and ends the search.
        if not is_tool_step(row):
            return None
        # Only the requests it asked FIRST count (G-408, item 8): a step whose
        # every request repeats an earlier step's approval id asked nothing.
        ix = _index(rows)
        asked = [
            request
            for request in _dicts(row.get("tool_approval_requests"))
            if not ix.asked_earlier(request.get("approval_id"), index)
        ]
        return index if asked or asked_apart else None
    return None


def is_tool_step(row: Mapping[str, Any]) -> bool:
    """Whether a stored row is a STEP with tool calls (G-408, the TS 0.11.x
    #92 rule the PHP reference adopted): an assistant row whose
    ``tool_calls`` is a list holding AT LEAST ONE object; its calls are
    exactly those objects, in order (:func:`step_calls`). THE one rule every
    reader selects a step by -- the paused step, a step's calls, their
    answered lookup, the replaced check, a mark's target, the supersede and
    the replay -- so no reader ever takes a row another reader passes over. A
    row whose calls are a JSON string, a number, null, an object, a list of
    strings or of JSON-string calls is not a step: it replays as a text
    row with no calls."""
    return row.get("type") == "assistant" and bool(step_calls(row))


def step_calls(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A step's calls, by the :func:`is_tool_step` rule: the objects of its
    ``tool_calls`` list, in order (none when it is not a list)."""
    return _dicts(row.get("tool_calls"))


@_reading
def last_tool_step(rows: Sequence[Mapping[str, Any]]) -> int | None:
    """The index of the last :func:`is_tool_step` row, or None."""
    return next((i for i in range(len(rows) - 1, -1, -1) if is_tool_step(rows[i])), None)


@_reading
def pending_approval_ids(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The approval ids the run paused at the transcript tail is still waiting
    on: issued by the last assistant step and not yet answered (G-354).

    Read from the stored rows: the step :func:`requested_step` selects (a
    user turn, or an assistant step that asked nothing, ends the scope), less
    every id answered after it. An id answered once is no longer pending, and
    neither is one a harness mark ended or replaced (G-387 round 14): a
    replaced step is never answerable, whatever row follows its denial. Nor
    is one whose call already has an outcome (G-387 round 16).
    """
    index = requested_step(rows)
    if index is None:
        return []
    answered: set[str] = ended_approval_ids(rows) | superseded_approval_ids(rows)
    # A started call is answered-in-progress (G-387 round 15), never pending.
    answered |= {a for a in started_calls(rows, index).values() if isinstance(a, str)}
    for row in rows[index + 1 :]:
        if row.get("type") == "tool_result":
            for response in _dicts(row.get("tool_approval_responses")):
                if isinstance(response.get("approval_id"), str):
                    answered.add(response["approval_id"])
    # A call that already has an OUTCOME (any result its step owns: a
    # denial, "No approval response provided", a host's result) keeps no
    # approval pending (G-387 round 16), paired exactly as the resolver
    # (:func:`step_requests`, :func:`call_results`) and the replay read it.
    done = set(call_results(step_calls(rows[index]), owned_rows(rows, index)))
    done |= set(started_calls(rows, index))  # answered-in-progress, or interrupted
    pending: list[str] = []
    # Only the requests the step asked FIRST (G-408): see step_requests().
    for request, call in step_requests(rows, index):
        approval_id = request.get("approval_id")
        if call is not None and call in done:
            continue
        if isinstance(approval_id, str) and approval_id and approval_id not in answered:
            pending.append(approval_id)
    return list(dict.fromkeys(pending))


@_reading
def decided_unresolved_ids(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The approval ids the run paused at the transcript tail asked for that
    a person has DECIDED and whose call has no result yet: decisions a
    resume would still act on (G-387 round 10).

    The same scope as :func:`pending_approval_ids`, newest first: a user
    turn, or an assistant step that asked nothing, ends it.
    """
    index = requested_step(rows)
    if index is None:
        return []
    # Ended or replaced (a harness mark): never acted on (G-387 round 14).
    closed = ended_approval_ids(rows) | superseded_approval_ids(rows)
    decided: set[str] = set()
    for row in rows[index + 1 :]:
        kind = row.get("type")
        if kind == "tool_result":
            for response in _dicts(row.get("tool_approval_responses")):
                if isinstance(response.get("approval_id"), str):
                    decided.add(response["approval_id"])
        elif kind == "tool_approval_response" and isinstance(row.get("approval_id"), str):
            decided.add(row["approval_id"])
    # Which call has a result is matched BY POSITION (G-387 round 13): a
    # result under a repeated id answers ONE call, never every call that
    # carries the id.
    done = set(call_results(step_calls(rows[index]), step_rows(rows, index)))
    done |= set(started_calls(rows, index))
    found: list[str] = []
    for request, call in step_requests(rows, index):
        approval_id = request.get("approval_id")
        if (
            isinstance(approval_id, str)
            and approval_id in decided
            and approval_id not in closed
            and (call is None or call not in done)
        ):
            found.append(approval_id)
    return list(dict.fromkeys(found))


@_reading
def ended_approval_ids(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """The approval ids whose call a runner start ended, recorded as not run
    (G-387 rounds 10 and 11): never approved, whatever decision was recorded.

    Recognised ONLY by :data:`ENDED_BY_START`, the field the harness writes on
    the tool result row its task row closes the calls with, naming the ended
    APPROVAL ids. A result's text is never read (a tool can return any text),
    and nothing a tool, a model or a host prompt sends reaches that field: a
    tool's output is a result string, its arguments and a provider's state
    live inside other rows. Scoped to its own step: a mark ends only approval
    ids the last assistant step before it asked for, never anything matched by
    a tool call id, which providers reuse across turns.

    ANY tool result row after the approval's request row and before the next
    assistant row counts (G-387 round 13), not only the first one carrying the
    call's id: a step whose calls share an id has an earlier, unmarked result
    row for the call that already ran, and that row must not hide the mark the
    start wrote. The key is the harness's alone, so this is no looser.
    """
    return _marked(rows, ENDED_BY_START)


@_reading
def superseded_approval_ids(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """The approval ids whose call was denied because a later step replaced
    the step it was asked on (DECISION B, G-387 round 13): never approved,
    whatever decision was recorded. Recognised only by :data:`SUPERSEDED`,
    scoped exactly as :func:`ended_approval_ids` is; and, in a thread the
    0.5.x line wrote, the approvals of the calls its :data:`REPLACED_STEP`
    rows answer (G-387 round 13)."""
    found = _marked(rows, SUPERSEDED)
    for row in rows:
        mark = honoured(row, REPLACED_STEP)
        if row.get("type") != "tool_result" or not isinstance(mark, dict):
            continue
        position = mark.get("position")
        if type(position) is not int or not 1 <= position <= len(rows):
            continue
        step = position - 1
        if rows[step].get("type") != "assistant":
            continue
        answered = call_results(step_calls(rows[step]), [row])
        for request, call in step_requests(rows, step):
            approval = request.get("approval_id")
            if call in answered and isinstance(approval, str) and approval:
                found.add(approval)
    return found


def _marked(rows: Sequence[Mapping[str, Any]], key: str) -> set[str]:
    """The approval ids a harness mark ``key`` names on a tool result row of
    the step that asked for them (after its request row, before the next
    assistant row). Honoured only on a row the harness wrote (G-387 round
    16, ONE TRUST SIGNAL): see :func:`honoured`."""
    ended: set[str] = set()
    asked: set[str] = set()
    for row in rows:
        kind = row.get("type")
        if kind == "assistant":
            asked = {
                request["approval_id"]
                for request in _dicts(row.get("tool_approval_requests"))
                if isinstance(request.get("approval_id"), str) and request["approval_id"]
            }
        elif kind == "tool_result":
            ended.update(
                approval for approval in _ended_mark(honoured(row, key)) if approval in asked
            )
    return ended


def honoured(row: Mapping[str, Any], key: str) -> object:
    """The value of the harness mark ``key`` on ``row`` when it COUNTS, else
    None (G-387 round 16, ONE TRUST SIGNAL). A mark counts only on a tool
    result row the harness itself wrote: read with :data:`HARNESS` set, which
    :meth:`~prism_harness.thread.Thread.rows` sets from the stored entry's
    own flag, never from the message, and only the runtime's private in-run
    write (and the denials a superseding write makes the harness write) set
    that flag. A run id is never a trust signal: a row any caller records,
    under any run id or none, carries no mark.

    The one exception is the 0.5.x line's :data:`REPLACED_STEP` row, which
    that line stored with no flag: an unflagged one counts only in the shape
    that line wrote, every result on it the replaced denial
    (:data:`SUPERSEDED_RESULT`). So the most such a row can do is deny an
    earlier step's call, which never runs anyway: it fails closed."""
    if row.get("type") != "tool_result" or key not in row:
        return None
    if row.get(HARNESS) is True:
        return row.get(key)
    if key == REPLACED_STEP:
        results = _dicts(row.get("tool_results"))
        raw = row.get("tool_results")
        if (
            isinstance(raw, list)
            and len(results) == len(raw)
            and all(entry.get("result") == SUPERSEDED_RESULT for entry in results)
        ):
            return row.get(key)
    return None


def _ended_mark(value: object) -> list[str]:
    """The approval ids an ended mark names: ONLY the reference shape,
    ``{approval_ids: [...]}`` (G-387 round 12). Any other value, the
    round-11 list included (it never shipped), names nothing."""
    if not isinstance(value, dict):
        return []
    ids = value.get("approval_ids")
    if not isinstance(ids, list):
        return []
    return [approval for approval in ids if isinstance(approval, str) and approval]


#: The field a runner start's task row writes on the tool result row that
#: closes the calls still pending on the child (G-387 rounds 11 and 12):
#: ``{approval_ids: [...]}``, the approvals it ended, the PHP reference's
#: shape. Written by the harness alone, and the only thing that marks a call
#: as ended by a start.
ENDED_BY_START = "harness_ended_by_start"


#: The field on the tool result row that denies a superseded step's open
#: gated calls (DECISION B, G-387 round 13): ``{approval_ids: [...]}``, the
#: PHP reference's shape, last on the row. Written by the harness alone.
SUPERSEDED = "harness_superseded"

#: The result each open gated call of a superseded step is given: the PHP
#: reference's text, the same in every language.
SUPERSEDED_RESULT = "Tool call was not run because a later step replaced it"


@_reading
def superseding_denials(
    stored: Sequence[tuple[Mapping[str, Any], str | None]],
    batch: Sequence[dict[str, Any]],
    run_id: str | None,
    inside: str | None = None,
    only_a_copy: Callable[[Mapping[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """``batch`` (recorded under ``run_id``) with, before each row of it that
    SUPERSEDES the paused step, that step's denials (DECISION B, G-387 round
    13). ``stored`` is the thread so far, each row with the run that recorded
    it.

    The paused step is the last assistant row with tool calls. Its OWNING
    runs are the run that recorded it and every run that recorded a result of
    one of its calls. A later assistant row with tool calls always supersedes
    it; an assistant text row or a user row supersedes it unless the
    RUNTIME records it inside one of those runs (``inside``, the run the
    runtime is recording for; None for any caller). A run id a caller passes,
    the step's own included, is outside: a host's row always supersedes. Each of
    its calls with no result (by position, see :func:`call_results`) gets ONE
    denial, :data:`SUPERSEDED_RESULT`, on one tool result row marked
    :data:`SUPERSEDED` with the approvals those calls were asked under (each
    call's own, :func:`step_requests`), in call order. Applied row by row, so
    a batch holding several steps denies each one it replaces.

    A row ``only_a_copy`` names (a host row every reader reads as no row at
    all: :func:`is_only_a_copy`) supersedes nothing."""
    rows: list[Mapping[str, Any]] = [row for row, _ in stored]
    runs: list[str | None] = [run for _, run in stored]
    out: list[dict[str, Any]] = []
    for message in batch:
        copied = only_a_copy is not None and only_a_copy(message)
        denial = None if copied else _denial_before(rows, runs, message, inside)
        for row in ([] if denial is None else [denial]) + [message]:
            out.append(row)
            rows.append(row)
            runs.append(run_id)
    return out


def _denial_before(
    rows: Sequence[Mapping[str, Any]],
    runs: Sequence[str | None],
    message: Mapping[str, Any],
    run_id: str | None,
) -> dict[str, Any] | None:
    kind = message.get("type")
    with_calls = is_tool_step(message)
    if not with_calls and kind not in ("assistant", "user"):
        return None
    step = last_tool_step(rows)
    if step is None:
        return None
    calls = step_calls(rows[step])
    answered: set[int] = set()
    owners: set[str | None] = {runs[step]}
    mine = [index for index in range(step + 1, len(rows)) if belongs_to(rows, index, step)]
    # Read across the step's rows together, never row by row: a runtime row
    # holds only the results its step did not hold yet (G-387 round 15).
    answered |= set(call_results(calls, [rows[index] for index in mine]))
    for index in mine:
        if _dicts(rows[index].get("tool_results")) or answers_step(rows, index) == step:
            owners.add(runs[index])  # a result's run, or the resolver's started row
    # A call the resolver has STARTED is answered-in-progress (G-387 round
    # 15): it may be running right now, so it gets no denial; its result
    # pairs to it wherever it lands.
    answered |= set(started_calls(rows, step))
    if not with_calls and run_id is not None and run_id in owners:
        return None  # the harness's own row, in a run that owns the step
    open_calls = [index for index in range(len(calls)) if index not in answered]
    if not open_calls:
        return None
    own = {call: request.get("approval_id") for request, call in step_requests(rows, step)}
    row = tool_result_row(
        [
            {
                "tool_call_id": _text(calls[index].get("id")),
                "tool_name": _text(calls[index].get("name")),
                "args": usable_arguments(calls[index].get("arguments")) or {},
                "result": SUPERSEDED_RESULT,
                "tool_call_result_id": _nullable_text(calls[index].get("result_id")),
                "artifacts": [],
            }
            for index in open_calls
        ]
    )
    row[SUPERSEDED] = {
        "approval_ids": list(
            dict.fromkeys(
                approval
                for approval in (own.get(index) for index in open_calls)
                if isinstance(approval, str) and approval
            )
        )
    }
    return row


#: The key the 0.5.x line writes on the row answering an EARLIER step's
#: calls that a later step replaced, ``{position: <the thread position of
#: that step's assistant row>}``, with :data:`SUPERSEDED_RESULT` per call.
#: Main reads it (G-387 round 13: a 0.27 main reads the threads its released
#: line wrote) and writes it for the same case: an earlier step of a thread
#: that line wrote whose calls a later step left with no outcome.
REPLACED_STEP = "harness_replaced_step"


@_reading
def belongs_to(rows: Sequence[Mapping[str, Any]], index: int, step: int) -> bool:
    """Whether the row at ``index``, recorded after the step at index
    ``step``, may answer it: every row does, except one MARKED for another
    step -- an honoured :data:`ANSWERS_STEP` mark (see :func:`answers_step`)
    or a :data:`REPLACED_STEP` row -- which answers only the step it names,
    wherever it sits."""
    marked = _marked_for(rows, index)
    return marked is None or marked == step


def _marked_for(rows: Sequence[Mapping[str, Any]], index: int) -> int | None:
    """The step index a mark on the row at ``index`` names, or None when it
    carries none that counts. A :data:`REPLACED_STEP` row whose position is
    not a whole number names no step (-1)."""
    return _index(rows).marked[index]


def _marked_for_raw(rows: Sequence[Mapping[str, Any]], index: int, named: int | None) -> int | None:
    if named is not None:
        return named
    mark = honoured(rows[index], REPLACED_STEP)
    if not isinstance(mark, dict):
        return None
    position = mark.get("position")
    return position - 1 if type(position) is int else -1


#: The mark on every tool result row the runtime writes for a step's calls
#: (G-387 round 15, the PHP reference's shape): ``{position}``, the thread
#: position of the step it answers, LAST on the row. Such a row answers that
#: step wherever it lands, so a step another writer records while a call
#: runs never takes the call's result. Honoured only on a row the harness
#: wrote (``"harness": true`` as read, never a key a caller can store: see
#: :meth:`~prism_harness.thread.Thread.rows`) and only when it names an
#: EARLIER step holding a call with the id and tool name of every result on
#: the row; otherwise the row is its segment's, which fails closed. Stripped
#: from the replay.
ANSWERS_STEP = "harness_answers_step"

#: The write-ahead row the resolver records immediately before it runs ONE
#: approved call (G-387 round 15), in that call's own segment:
#: ``{tool_results: [], tool_approval_responses: [], harness_started:
#: {tool_call_id, tool_name, approval_id}, harness_answers_step: {position}}``.
#: A call with a started row and no result is ANSWERED-IN-PROGRESS: a
#: superseding row denies it nothing, it is not pending, awaits no decision
#: and never runs again. If no result ever lands it reads
#: :data:`INTERRUPTED_RESULT`. Never replayed.
STARTED = "harness_started"

#: What a started call that never got a result reads as (a crash, a
#: timeout): it may have run, so it is never run again without a fresh
#: approval. The PHP reference's text, the same in every language.
INTERRUPTED_RESULT = "Tool call was interrupted, it may have run"

#: The one outcome of a call the harness never started: its started row
#: could not be written, so it did not run (G-387 round 17).
NOT_STARTED_RESULT = "Not run: the call could not be started."

#: The read-only flag :meth:`~prism_harness.thread.Thread.rows` puts on a
#: tool result row the harness itself wrote (under its private in-run
#: write); the only rows whose marks are honoured. Never taken from a
#: stored message.
HARNESS = "harness"


def started_row(call: Mapping[str, Any], approval_id: str | None, position: int) -> dict[str, Any]:
    """The write-ahead row for ``call`` of the step at thread ``position``:
    ``approval_id`` the approval it runs under, or None for a call the step
    runs at once (an UNGATED call, G-387 round 16: the reference's shape,
    ``"approval_id": null``)."""
    return {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_responses": [],
        STARTED: {
            "tool_call_id": _text(call.get("id")),
            "tool_name": _text(call.get("name")),
            "approval_id": approval_id,
        },
        ANSWERS_STEP: {"position": position},
    }


def answering_step(row: Mapping[str, Any], position: int) -> dict[str, Any]:
    """``row`` with :data:`ANSWERS_STEP` naming the step at ``position``, LAST."""
    marked = {key: value for key, value in row.items() if key != ANSWERS_STEP}
    marked[ANSWERS_STEP] = {"position": position}
    return marked


def _started_of(row: Mapping[str, Any]) -> tuple[str, str, str | None] | None:
    value = row.get(STARTED)
    if not isinstance(value, dict):
        return None
    call_id, name, approval = (
        value.get("tool_call_id"),
        value.get("tool_name"),
        value.get("approval_id"),
    )
    if (
        isinstance(call_id, str)
        and isinstance(name, str)
        and (approval is None or isinstance(approval, str))
    ):
        return call_id, name, approval
    return None


@_reading
def answers_step(rows: Sequence[Mapping[str, Any]], index: int) -> int | None:
    """The index of the step the row at ``index`` answers by an HONOURED
    :data:`ANSWERS_STEP` mark, or None. Honoured only on a tool result row
    the harness wrote (:data:`HARNESS`), naming by position an EARLIER step
    (:func:`is_tool_step`) that has a call with the id and tool name of every
    result on the row (of a started row: of its call). A mark failing any of
    that changes nothing: the row is read as if it had none."""
    return _index(rows).answers[index]


def _answers_step_raw(rows: Sequence[Mapping[str, Any]], index: int) -> int | None:
    row = rows[index]
    if row.get("type") != "tool_result" or row.get(HARNESS) is not True:
        return None
    mark = row.get(ANSWERS_STEP)
    position = mark.get("position") if isinstance(mark, dict) else None
    if type(position) is not int or not 1 <= position <= index:
        return None
    step = position - 1
    calls = step_calls(rows[step]) if rows[step].get("type") == "assistant" else []
    if not calls:
        return None
    named = {(_text(call.get("id")), _text(call.get("name"))) for call in calls}
    if STARTED in row:
        started = _started_of(row)
        if started is None or _dicts(row.get("tool_results")):
            return None
        wanted = [(started[0], started[1])]
    else:
        wanted = [
            (_text(entry.get("tool_call_id")), _text(entry.get("tool_name")))
            for entry in _dicts(row.get("tool_results"))
        ]
    return step if all(pair in named for pair in wanted) else None


@_reading
def owned_rows(rows: Sequence[Mapping[str, Any]], step: int) -> list[Mapping[str, Any]]:
    """Every row that answers the step at index ``step`` (G-387 rounds 13b
    and 15): the rows of its SEGMENT (after it, before the next step) not
    marked for another step, and every row marked for it anywhere after."""
    owned = _index(rows).owned.get(step)
    if owned is not None:
        return [rows[index] for index in owned]
    found: list[Mapping[str, Any]] = []
    segment = True
    for index in range(step + 1, len(rows)):
        if is_tool_step(rows[index]):
            segment = False
            continue
        marked = _marked_for(rows, index)
        if (marked is None and segment) or marked == step:
            found.append(rows[index])
    return found


@_reading
def started_calls(rows: Sequence[Mapping[str, Any]], step: int) -> dict[int, str | None]:
    """The calls of the step at index ``step`` an HONOURED started row names
    (G-387 round 15), by call index, each with the approval it runs under.
    Paired with the call whose own request carries that approval and whose
    id and tool name it names, else the first such call not yet named."""
    ix = _index(rows)
    memo = ix.started.get(step)
    if memo is not None:
        return dict(memo)
    calls = step_calls(rows[step])
    own = {call: request.get("approval_id") for request, call in step_requests(rows, step)}
    found: dict[int, str | None] = {}
    candidates = ix.owned.get(step)
    for index in candidates if candidates is not None else range(step + 1, len(rows)):
        if ix.answers[index] != step:
            continue
        started = _started_of(rows[index])
        if started is None:
            continue
        call_id, name, approval = started
        same = [
            i
            for i, call in enumerate(calls)
            if i not in found
            and _text(call.get("id")) == call_id
            and _text(call.get("name")) == name
        ]
        mine = [i for i in same if own.get(i) == approval]
        for pick in (mine, same):
            if pick:
                found[pick[0]] = approval
                ix.started_at.setdefault(step, {})[pick[0]] = index
                break
    ix.started[step] = found
    return dict(found)


@_reading
def in_progress_calls(rows: Sequence[Mapping[str, Any]], step: int) -> set[int]:
    """The calls of the step at index ``step`` that are ANSWERED-IN-PROGRESS
    (or, once nothing is running, INTERRUPTED): a started row and no result
    among the rows the step owns."""
    done = call_results(step_calls(rows[step]), owned_rows(rows, step))
    return {call for call in started_calls(rows, step) if call not in done}


@_reading
def step_rows(rows: Sequence[Mapping[str, Any]], step: int) -> list[Mapping[str, Any]]:
    """The rows after the step at index ``step`` that may answer it.

    ABSOLUTE SEGMENT OWNERSHIP (G-387 round 13b): read for the LAST step with
    tool calls, so these are its segment; an earlier step reads only the rows
    before the next step with tool calls (:func:`replaced_earlier_steps`). A
    result is never moved to another step's call because its arguments match
    that call exactly: every call keeps exactly one outcome, and nothing runs
    twice. The one exception is the 0.5.x line's
    :data:`REPLACED_STEP` row, which names its step's position: it answers
    only that step (denials, never a run), and never this one."""
    return [rows[i] for i in range(step + 1, len(rows)) if belongs_to(rows, i, step)]


@_reading
def replaced_earlier_steps(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[int, list[dict[str, Any]]]]:
    """Every EARLIER step with tool calls (one a later step with tool calls
    followed) whose calls have no outcome, by index, with those calls
    (G-387 round 13). Main denies such calls when the later step is recorded;
    a thread the 0.5.x line wrote can hold one it never answered. A result
    counts when recorded between the step and the next one, or marked for it
    (:data:`REPLACED_STEP`) anywhere after."""
    steps = _index(rows).steps
    found: list[tuple[int, list[dict[str, Any]]]] = []
    for at, _ in pairwise(steps):
        calls = step_calls(rows[at])
        # Its segment's rows not marked elsewhere and every row marked for
        # it: exactly the rows it owns (one pass, G-387 round 16).
        answered = call_results(calls, owned_rows(rows, at))
        # A started call that has no result is answered-in-progress (G-387
        # round 15): it may still be running, so it is never denied.
        busy = set(started_calls(rows, at))
        open_calls = [
            call for index, call in enumerate(calls) if index not in answered and index not in busy
        ]
        if open_calls:
            found.append((at, open_calls))
    return found


@_reading
def step_superseded(
    stored: Sequence[tuple[Mapping[str, Any], str | None]],
) -> bool:
    """Whether the last step with tool calls was superseded by a row already
    in the thread (an assistant or user row recorded outside its owning
    runs, :func:`superseding_denials`) without being answered for it: a
    thread the 0.5.x line wrote, which denied a superseded step only when it
    resumed it. Its calls with no result are then answered with
    :data:`SUPERSEDED_RESULT` (G-387 round 13)."""
    rows = [row for row, _ in stored]
    runs = [run for _, run in stored]
    step = last_tool_step(rows)
    if step is None:
        return False
    calls = step_calls(rows[step])
    owners: set[str | None] = {runs[step]}
    for index in range(step + 1, len(rows)):
        if belongs_to(rows, index, step) and (
            call_results(calls, [rows[index]]) or answers_step(rows, index) == step
        ):
            owners.add(runs[index])
    return any(
        rows[index].get("type") in ("assistant", "user")
        and (runs[index] is None or runs[index] not in owners)
        for index in range(step + 1, len(rows))
    )


def replaced_step_row(position: int, calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The row answering ``calls`` of the earlier step at thread POSITION
    ``position`` (its ``entry.position``, never a list index) with one denial
    each, in the 0.5.x line's shape."""
    row = tool_result_row(
        [
            {
                "tool_call_id": _text(call.get("id")),
                "tool_name": _text(call.get("name")),
                "args": usable_arguments(call.get("arguments")) or {},
                "result": SUPERSEDED_RESULT,
                "tool_call_result_id": _nullable_text(call.get("result_id")),
                "artifacts": [],
            }
            for call in calls
        ]
    )
    row[REPLACED_STEP] = {"position": position}
    return row


#: What a call still pending on a child is answered with when a runner start
#: gives the child a new task (G-387 round 9): the PHP reference's text (round
#: 12), so the row reads the same in every language. Nothing reads it to
#: decide anything; :data:`ENDED_BY_START` marks the call ended.
DELEGATION_ENDED = "Not run: the delegation this call was proposed under ended."


@_reading
def approval_tool_scope(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], bool] | None:
    """Stored approval authority, separate from the provider replay view."""
    # The step is the one requested_step() selects (G-397), read on the
    # view, where a 0.1.0 step's separate request rows are folded into it.
    view = thread_view(rows)
    at = requested_step(view)
    for row in [] if at is None else [view[at]]:
        requests = row.get("tool_approval_requests", [])
        if not requests:
            return None
        ids = {request["approval_id"] for request in requests}
        stored = next(
            (
                candidate
                for candidate in reversed(rows)
                if candidate.get("type") == "assistant"
                and isinstance(candidate.get("tool_approval_requests"), list)
                and len(candidate["tool_approval_requests"]) == len(requests)
                and all(
                    isinstance(request, dict)
                    and isinstance(request.get("approval_id"), str)
                    and request["approval_id"] in ids
                    for request in candidate["tool_approval_requests"]
                )
            ),
            None,
        )
        scope = stored.get("harness_tool_names") if stored is not None else None
        if isinstance(scope, list) and all(
            isinstance(name, str) and name not in ("", "*") for name in scope
        ):
            return list(dict.fromkeys(scope)), False
        # No offer the runtime stored (an older worker's step, or a HOST's:
        # the offer is run state, read only on the harness's own step). Only
        # the calls this step asked a person about are knowable: every one
        # of them, approved or not (G-387 round 17, the reference's rule),
        # so the resolution can answer each as it answers a step the runtime
        # wrote. A call still runs only on its own approval.
        requested_calls = {request["tool_call_id"] for request in requests}
        names = [
            call["name"]
            for call in row.get("tool_calls", [])
            if call.get("id") in requested_calls
            and isinstance(call.get("name"), str)
            and call["name"] not in ("", "*")
        ]
        return list(dict.fromkeys(names)), True
    return None


@_reading
def unusable_stored_calls(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """The ids of stored calls whose arguments cannot be used.

    Read from the rows as written, because the thread view has already replaced
    such arguments with none, and an approved call must not run on an empty set
    nobody sent.

    Read from the one turn being resumed -- the last stored assistant row with
    tool calls -- never the whole thread: providers that number calls per
    response reuse ids, and an older turn's unusable call must not refuse a
    newer call that carries the same id.
    """
    for row in reversed(rows):
        if is_tool_step(row):
            return {_text(call.get("id")) for call in step_calls(row) if malformed_arguments(call)}
    return set()


@_reading
def first_decisions(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The decisions recorded for the turn being resumed, by approval id.

    Read from the stored rows after the last assistant row with tool calls:
    ``tool_approval_responses`` on tool result rows, and 0.3.0's single
    ``tool_approval_response`` rows. The FIRST decision recorded for an id is
    the one that counts, here and in every reader that decides what runs; a
    later one for the same id is an answer to a question already answered --
    except that ANY DENY IS FINAL (G-401): a later deny revokes an approve.

    The thread VIEW still folds a later decision over an earlier one in the
    earlier one's position: that is what a provider is shown, pinned by the
    cross-language thread rows corpus, and it decides nothing.
    """
    start = last_tool_step(rows)
    decisions: dict[str, dict[str, Any]] = {}
    if start is None:
        return decisions
    # Only a decision recorded before its call was acted on counts (G-387
    # round 16): a raw denial after the call started or ran is not one.
    acted = acted_at(rows)
    for index in range(start + 1, len(rows)):
        row = rows[index]
        if not belongs_to(rows, index, start):
            continue  # another step's answer, wherever it landed
        kind = row.get("type")
        if kind == "tool_result":
            responses = _dicts(row.get("tool_approval_responses"))
        elif kind == "tool_approval_response":
            responses = [dict(row)]
        else:
            continue
        for response in responses:
            if isinstance(response.get("approval_id"), str) and _counts(
                acted, response["approval_id"], index
            ):
                approval = response["approval_id"]
                found = decisions.get(approval)
                # ANY DENY IS FINAL (G-401): the first decision stands, unless
                # a later one denies an approve.
                if found is None or (found["approved"] and response.get("approved") is not True):
                    decisions[approval] = _decision(response)
    return decisions


@_reading
def paused_approval_row(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The stored assistant row whose approvals the transcript tail is waiting
    on, or None.

    The step :func:`requested_step` selects (G-397), when it carries its
    requests itself.
    """
    index = requested_step(rows)
    if index is None or not _dicts(rows[index].get("tool_approval_requests")):
        return None
    return rows[index]


def carried_agent_spend(value: object) -> tuple[float, int]:
    """What a paused row's ``harness_agent_spend`` says its agent had spent.

    ``(cost_usd, unmetered_runs)``. A value that is not exactly a finite
    non-negative cost and a non-negative whole count is carried as one
    unmetered run, so a spend ceiling refuses (``budget_unpriced``) rather than
    starting again from nothing.
    """
    if isinstance(value, Mapping):
        cost, unmetered = value.get("cost_usd"), value.get("unmetered_runs")
        if (
            isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(cost)
            and cost >= 0
            and isinstance(unmetered, int)
            and not isinstance(unmetered, bool)
            and unmetered >= 0
        ):
            return float(cost), unmetered
    return 0.0, 1


#: The result every gated call of a step with a repeated call id is given
#: (G-392), identical in every language.
REPEATED_CALL_ID = "Tool call was not run because another call in this step has the same id"


def repeats_call_ids(assistant: Mapping[str, Any]) -> bool:
    """Whether a tool call id repeats among one step's calls (an empty or
    missing id counts), or a ``tool_call_id`` or an ``approval_id`` among its
    approval requests (G-392, G-387 round 13).

    Such a step cannot say which decision answers which call, so none of its
    gated calls runs.
    """
    ids = [_text(call.get("id")) for call in step_calls(assistant)]
    requests = _dicts(assistant.get("tool_approval_requests"))
    asked = [_text(request.get("tool_call_id")) for request in requests]
    # A repeated APPROVAL id (G-387 round 13) cannot say which call it
    # decides either: the same step, failed closed.
    approvals = [_text(request.get("approval_id")) for request in requests]
    return (
        len(set(ids)) != len(ids)
        or len(set(asked)) != len(asked)
        or len(set(approvals)) != len(approvals)
    )


def paired_requests(
    assistant: Mapping[str, Any], ran: Collection[int] = ()
) -> list[tuple[dict[str, Any], int | None]]:
    """Each approval request of one step with the index of the call it was
    issued for, or None (G-392).

    Paired by position: a request takes the first call, in call order, that
    has its ``tool_call_id`` and no request yet. The harness issues requests
    in call order, so with repeated ids every call still gets its own request,
    never the last one issued under that id. ``ran`` are the calls the step
    ran at once (G-387 round 13): a call that ran was asked nothing, so a
    request never pairs with one of them (it pairs with no call instead); an
    ungated call never receives an approval.
    """
    calls = step_calls(assistant)
    taken: set[int] = set()
    pairs: list[tuple[dict[str, Any], int | None]] = []
    for request in _dicts(assistant.get("tool_approval_requests")):
        wanted = _text(request.get("tool_call_id"))
        free = [
            i for i, call in enumerate(calls) if i not in taken and _text(call.get("id")) == wanted
        ]
        index = next((i for i in free if i not in ran), None)
        if index is not None:
            taken.add(index)
        pairs.append((request, index))
    return pairs


@_reading
def step_requests(
    rows: Sequence[Mapping[str, Any]], index: int
) -> list[tuple[dict[str, Any], int | None]]:
    """:func:`paired_requests` for the stored assistant row ``rows[index]``,
    knowing which of its calls the step ran at once: the ones the tool result
    row written right after it answers, before any decision (G-387 round 13).
    A request is never paired with an ungated call that shares its id. A row
    carrying any harness mark (a start's ended row, a superseded or a 0.5.x
    replaced-step denial) is a denial, never calls the step ran (round 14).

    An approval belongs ONLY to the step that FIRST asked for it (G-408): a
    request repeating an approval id an earlier assistant row already asked
    for (a copy of a step a host recorded) asks for nothing, so one decision
    never decides a call of another step."""
    ix = _index(rows)
    memo = ix.requests.get(index)
    if memo is not None:
        return list(memo)
    assistant = rows[index]
    requests = _dicts(assistant.get("tool_approval_requests"))
    if any(ix.asked_earlier(request.get("approval_id"), index) for request in requests):
        assistant = {
            **assistant,
            "tool_approval_requests": [
                request
                for request in requests
                if not ix.asked_earlier(request.get("approval_id"), index)
            ],
        }
    calls = step_calls(assistant)
    ids = [_text(call.get("id")) for call in calls]
    # The calls the step RAN at once: those its rows answer BEFORE the first
    # decision (the reference's CallPairing), and those an UNGATED started
    # row names (G-387 round 16: approval id null). Only a call whose id
    # REPEATS in the step can be one a request must skip (G-387 round 13): a
    # call alone with its id that a request names was gated, so the request
    # pairs with it whatever answered it (the resolver's "No approval
    # response provided" included).
    before: list[Mapping[str, Any]] = []
    named: set[int] = set()
    for at in ix.owned.get(index, []):
        row = rows[at]
        if row.get("type") == "tool_approval_response" or _dicts(
            row.get("tool_approval_responses")
        ):
            break
        if any(
            honoured(row, mark) is not None for mark in (ENDED_BY_START, SUPERSEDED, REPLACED_STEP)
        ):
            continue
        started = _started_of(row) if ix.answers[at] == index else None
        if started is not None and started[2] is None:
            pick = next(
                (
                    i
                    for i, call in enumerate(calls)
                    if i not in named
                    and _text(call.get("id")) == started[0]
                    and _text(call.get("name")) == started[1]
                ),
                None,
            )
            if pick is not None:
                named.add(pick)
        before.append(row)
    ran = {call for call in [*call_results(calls, before), *named] if ids.count(ids[call]) > 1}
    pairs = paired_requests(assistant, ran)
    ix.requests[index] = pairs
    return list(pairs)


@_reading
def asked_before(rows: Sequence[Mapping[str, Any]], index: int) -> set[str]:
    """Every approval id an assistant row (or a 0.1.0 request row) before
    ``rows[index]`` asked for."""
    asked: set[str] = set()
    for row in rows[:index]:
        asked |= _asks(row)
    return asked


def _asks(row: Mapping[str, Any]) -> set[str]:
    """The approval ids one row asks for: an assistant row's requests, or a
    0.1.0 request row's approvals."""
    if row.get("type") == "assistant":
        requests = _dicts(row.get("tool_approval_requests"))
        return {r["approval_id"] for r in requests if isinstance(r.get("approval_id"), str)}
    if row.get("type") == "tool_approval_request":
        approvals = _dicts(row.get("approvals"))
        return {a["id"] for a in approvals if isinstance(a.get("id"), str)}
    return set()


class _Index:
    """What every reader needs of one list of rows, in ONE forward pass
    (G-387 round 16): the steps, the first row asking each approval id, each
    row's honoured mark, the rows each step OWNS, and (filled on first use)
    each step's paired requests and started calls. Readers that ask the same
    rows many questions (the replay, the resolver, the pending readers) share
    it, so no reader rescans the thread per row or per step."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        count = len(rows)
        self.steps: list[int] = []
        self.first_ask: dict[str, int] = {}
        self.answers: list[int | None] = []
        self.marked: list[int | None] = []
        self.owned: dict[int, list[int]] = {}
        self.requests: dict[int, list[tuple[dict[str, Any], int | None]]] = {}
        self.started: dict[int, dict[int, str | None]] = {}
        self.started_at: dict[int, dict[int, int]] = {}
        self.acted: dict[str, int] | None = None
        self.asked_by: dict[str, int] | None = None
        current: int | None = None
        for index in range(count):
            row = rows[index]
            for approval in _asks(row):
                self.first_ask.setdefault(approval, index)
            named = _answers_step_raw(rows, index)
            marked = _marked_for_raw(rows, index, named)
            self.answers.append(named)
            self.marked.append(marked)
            if is_tool_step(row):
                self.steps.append(index)
                self.owned[index] = []
                current = index
                continue
            if marked is None:
                if current is not None:
                    self.owned[current].append(index)
            elif marked in self.owned and marked < index:
                self.owned[marked].append(index)

    def asked_earlier(self, approval: object, index: int) -> bool:
        """Whether a row before ``rows[index]`` asked for ``approval``."""
        return isinstance(approval, str) and self.first_ask.get(approval, index) < index


_INDEXES = threading.local()


def _index(rows: Sequence[Mapping[str, Any]]) -> _Index:
    """The :class:`_Index` of ``rows``, built once per list and kept for the
    last list read on this thread. It is reused only while that list still
    holds the SAME row objects, in order (G-387 round 17): checked once per
    top-level reader call (:func:`_reading`), by identity, so a list a host
    edits in place (an item replaced, at the same length) is indexed again,
    never read through a stale index. Within one reader call only the
    length is checked again (a reader that builds a list appends to it). A
    reader takes each row's
    CONTENT as it is when called: edit a row in place between two reader
    calls and pass the edited row as a new object, or a new list."""
    cached = getattr(_INDEXES, "entry", None)
    if cached is not None and cached[0] is rows:
        found: _Index = cached[2]
        held: tuple[Mapping[str, Any], ...] = cached[1]
        if len(held) == len(rows) and (
            getattr(_INDEXES, "verified", None) is rows or all(map(operator.is_, held, rows))
        ):
            if getattr(_INDEXES, "depth", 0):
                _INDEXES.verified = rows
            return found
    built = _Index(rows)
    _INDEXES.entry = (rows, tuple(rows), built)
    if getattr(_INDEXES, "depth", 0):
        _INDEXES.verified = rows
    return built


#: The binding on every stored approval request, LAST (G-387 round 15, the
#: PHP reference's shape): ``{tool_name, args_digest}`` of the call the
#: request was issued for, ``args_digest`` being ``sha256:`` and the hex
#: SHA-256 of the RFC 8785 canonical JSON of its arguments. A call runs only
#: when its request's binding matches it.
CALL_BINDING = "harness_call"

#: The one outcome of an approved call whose start the decision that stands
#: refused: a denial recorded while it had no outcome (G-401, denial wins;
#: G-387 round 17, the reference's text).
START_DENIED = "Not run: this call was denied before it started."

#: The one outcome of an approved call that may not run because its request
#: does not bind it, or because it is no longer open: the reference's text.
NOT_THE_APPROVED_CALL = (
    "Not run: this call is not the one that was approved, or it is no longer open."
)


def binding_digest(arguments: object) -> str:
    """The digest a binding names for ``arguments``: of the decoded value when
    they are stored as a JSON string, and of ``{}`` for anything that is not
    an object or an array."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    if not isinstance(arguments, (dict, list)):
        arguments = {}
    return args_digest(arguments)


def bound_step(row: dict[str, Any]) -> dict[str, Any]:
    """An assistant step with each approval request carrying its binding,
    LAST: the call it was issued for, paired by position (the first call
    with its ``tool_call_id`` an earlier request of the step has not taken).
    A request no call answers gets none. Any other row unchanged."""
    if not is_tool_step(row) or not isinstance(row.get("tool_approval_requests"), list):
        return row
    calls = step_calls(row)
    taken: set[int] = set()
    requests: list[Any] = []
    for request in row["tool_approval_requests"]:
        if not isinstance(request, dict):
            requests.append(request)
            continue
        wanted = request.get("tool_call_id")
        index = next(
            (
                i
                for i, call in enumerate(calls)
                if i not in taken and isinstance(wanted, str) and call.get("id") == wanted
            ),
            None,
        )
        bare = {key: value for key, value in request.items() if key != CALL_BINDING}
        if index is not None:
            taken.add(index)
            bare[CALL_BINDING] = {
                "tool_name": _text(calls[index].get("name")),
                "args_digest": binding_digest(calls[index].get("arguments")),
            }
        requests.append(bare)
    return {**row, "tool_approval_requests": requests}


def binds(request: Mapping[str, Any], call: Mapping[str, Any], held: object = None) -> bool:
    """Whether an approval request's binding binds ``call``: its tool name
    and the digest of its arguments as stored (and ``held``, the arguments
    the resolver holds, when given) match. A request with NO binding (a row
    written before the rule) binds the call it is paired with; one present
    but malformed never binds."""
    if CALL_BINDING not in request:
        return True
    binding = request.get(CALL_BINDING)
    if not isinstance(binding, dict):
        return False
    name, digest = binding.get("tool_name"), binding.get("args_digest")
    if not isinstance(name, str) or not isinstance(digest, str):
        return False
    if name != call.get("name") or digest != binding_digest(call.get("arguments")):
        return False
    return held is None or digest == binding_digest(held)


@_reading
def held_results(rows: Sequence[Mapping[str, Any]], step: int) -> dict[tuple[str, str, str], int]:
    """How many results of each key (call id, tool name, canonical args) the
    step at index ``step`` already holds: the most any ONE row it owns holds
    (a resolution row restates; G-387 round 15, the fold's rule)."""
    held: dict[tuple[str, str, str], int] = {}
    for row in owned_rows(rows, step):
        if row.get("type") != "tool_result":
            continue
        normalised = _normalise(row, [])
        if normalised is None:
            continue
        here: dict[tuple[str, str, str], int] = {}
        for entry in normalised["tool_results"]:
            key = (entry["tool_call_id"], entry["tool_name"], _canonical(entry["args"]))
            here[key] = here.get(key, 0) + 1
        for key, count in here.items():
            held[key] = max(held.get(key, 0), count)
    return held


@_reading
def new_results(
    rows: Sequence[Mapping[str, Any]], step: int, entries: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """``entries`` less every result the step at index ``step`` already holds:
    EXACTLY ONE STORED OUTCOME PER CALL. A key (call id, tool name, canonical
    args) keeps only its occurrences BEYOND the most one owned row already
    holds, occurrence by occurrence (G-387 round 16, the reference's rule): a
    new result for one of two IDENTICAL calls answers the first still open
    (:func:`call_results`), so no earlier result is restated."""
    held = held_results(rows, step)

    def key_of(entry: Mapping[str, Any]) -> tuple[str, str, str]:
        args = entry.get("args")
        return (
            _text(entry.get("tool_call_id")),
            _text(entry.get("tool_name")),
            _canonical(args if isinstance(args, dict) else {}),
        )

    seen: dict[tuple[str, str, str], int] = {}
    kept: list[dict[str, Any]] = []
    for entry in entries:
        key = key_of(entry)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > held.get(key, 0):
            kept.append(dict(entry))
    return kept


def call_results(
    calls: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[int, dict[str, Any]]:
    """Which of one step's ``calls`` the tool result ``rows`` after it
    answer, by call INDEX, each with its first result (G-387 round 13).

    Matched BY POSITION, never through a map keyed by call id, where a result
    under a repeated id would answer every call carrying it. Within each row a
    result takes one call: the first, in call order, with its id that the row
    has not matched yet, preferring the one with its tool name and arguments,
    then its tool name. So a gated call that shares its id with an ungated
    one that ran stays unanswered. A row that repeats earlier results (a
    resume's, a start's) matches the same calls again."""
    matched: dict[int, dict[str, Any]] = {}
    for row in rows:
        if row.get("type") != "tool_result":
            continue
        normalised = _normalise(row, [])
        if normalised is None:
            continue
        entries = normalised["tool_results"]
        for entry, index in zip(entries, _assign_row(calls, entries, matched), strict=True):
            if index is not None:
                matched.setdefault(index, entry)
    return matched


def _assign_row(
    calls: Sequence[Mapping[str, Any]],
    entries: Sequence[Mapping[str, Any]],
    earlier: Mapping[int, Mapping[str, Any]],
) -> list[int | None]:
    """The call each result of ONE row answers (G-387 round 18, A3: the one
    assignment every reader and what is sent use), in TWO passes over the
    row: first every result to its own call (id, tool name and arguments),
    then the rest by id and tool name, then by id. In each, among the calls
    it matches, the first no earlier row answered, else the first this row
    has not taken. So a row's result is never given another call while its
    own call is in the step (a host copy's result never answers the call
    beside it)."""
    taken: set[int] = set()
    out: list[int | None] = [None] * len(entries)
    for exact in (True, False):
        for position, entry in enumerate(entries):
            if out[position] is not None:
                continue
            at = _answered_call(calls, entry, taken, earlier, exact)
            if at is not None:
                taken.add(at)
                out[position] = at
    return out


def _answered_call(
    calls: Sequence[Mapping[str, Any]],
    entry: Mapping[str, Any],
    taken: Collection[int],
    earlier: Mapping[int, Mapping[str, Any]] | None = None,
    exact_only: bool | None = None,
) -> int | None:
    """The call one stored result answers: see :func:`call_results`.

    Among the calls it matches best, the first call still without an
    outcome; else the first not yet taken in its own row (G-387 round 16, the
    reference's CallPairing: a runtime row never restates the results its
    step holds, so a new result for one of two calls with the same arguments
    answers the one still open). ``exact_only``: only the exact tier (True)
    or only the weaker ones (False), :func:`_assign_row`'s two passes."""
    wanted = _text(entry.get("tool_call_id"))
    free = [i for i, call in enumerate(calls) if i not in taken and _text(call.get("id")) == wanted]
    named = [i for i in free if _text(calls[i].get("name")) == entry.get("tool_name")]
    exact = [
        i
        for i in named
        if (usable_arguments(calls[i].get("arguments")) or {}) == (entry.get("args") or {})
    ]
    tiers = (
        (exact, named, free) if exact_only is None else (exact,) if exact_only else (named, free)
    )
    for found in tiers:
        if found:
            if earlier is None:
                return found[0]
            still = [i for i in found if i not in earlier]
            return (still or found)[0]
    return None


def ambiguous_calls(assistant: Mapping[str, Any]) -> set[str]:
    """The ids of the calls in one assistant turn whose approval expires rather than runs.

    A request for the call has no marker, and the call is stored as no
    arguments, which is also how 0.5.2 and earlier stored a call an earlier
    core had parsed from a bare number or boolean.

    Read from the one turn being resumed, never the whole thread: providers that
    number calls per response reuse ids, and an older turn's request must not
    decide a newer one. Pass the turn as the thread view gives it; a call whose
    stored arguments cannot be used is refused before this is asked.
    """
    unmarked = {
        _text(request.get("tool_call_id"))
        for request in _dicts(assistant.get("tool_approval_requests"))
        if not is_marked(request)
    }
    return {
        _text(call.get("id"))
        for call in step_calls(assistant)
        if _text(call.get("id")) in unmarked
        and isinstance(call.get("arguments"), Mapping)
        and len(call["arguments"]) == 0
    }


def _normalise(row: Mapping[str, Any], view: list[dict[str, Any]]) -> dict[str, Any] | None:
    kind = row.get("type")

    if kind == "assistant":
        step = assistant_row(
            row["content"] if isinstance(row.get("content"), str) else "",
            [
                ToolCallInput(
                    id=_text(call.get("id")),
                    name=_text(call.get("name")),
                    arguments=usable_arguments(call.get("arguments")) or {},
                    result_id=_nullable_text(call.get("result_id")),
                    reasoning_id=_nullable_text(call.get("reasoning_id")),
                    reasoning_summary=call["reasoning_summary"]
                    if isinstance(call.get("reasoning_summary"), list)
                    else None,
                )
                for call in step_calls(row)
            ],
            row["additional_content"] if isinstance(row.get("additional_content"), dict) else {},
            [
                {
                    "approval_id": _text(request.get("approval_id")),
                    "tool_call_id": _text(request.get("tool_call_id")),
                    **({"arguments_format": ARGUMENTS_AS_SENT} if is_marked(request) else {}),
                }
                for request in _dicts(row.get("tool_approval_requests"))
            ],
        )
        if _PLACING.get():
            step["tool_calls"] = [
                as_stored_call(sent) if malformed_arguments(stored) else sent
                for sent, stored in zip(step["tool_calls"], step_calls(row), strict=True)
            ]
        return step

    if kind == "tool_result":
        if isinstance(row.get("tool_results"), list) or isinstance(
            row.get("tool_approval_responses"), list
        ):
            return tool_result_row(
                [
                    {
                        "tool_call_id": _text(entry.get("tool_call_id")),
                        "tool_name": _text(entry.get("tool_name")),
                        "args": entry["args"] if isinstance(entry.get("args"), dict) else {},
                        "result": _text(entry.get("result")),
                        "tool_call_result_id": _nullable_text(entry.get("tool_call_result_id")),
                        "artifacts": entry["artifacts"]
                        if isinstance(entry.get("artifacts"), list)
                        else [],
                    }
                    for entry in _dicts(row.get("tool_results"))
                ],
                [_decision(decision) for decision in _dicts(row.get("tool_approval_responses"))],
            )

        # 0.1.0: one row per call, with no arguments on it.
        return tool_result_row(
            [
                {
                    "tool_call_id": _text(row.get("tool_call_id")),
                    "tool_name": _text(row.get("name")),
                    "args": {},
                    "result": _text(row.get("result")),
                    "tool_call_result_id": None,
                    "artifacts": [],
                }
            ]
        )

    if kind == "tool_approval_request":
        # 0.1.0 kept the request in its own row, keyed by the CALL id. It
        # belongs to the assistant turn before it.
        assistant = next((c for c in reversed(view) if c["type"] == "assistant"), None)

        if assistant is not None:
            for approval in _dicts(row.get("approvals")):
                assistant["tool_approval_requests"].append(
                    {
                        "approval_id": _text(approval.get("id")),
                        "tool_call_id": _text(approval.get("id")),
                    }
                )

        return None

    if kind == "tool_approval_response":
        return tool_result_row([], [_decision(row)])

    # Any other row as stored, less the harness's read-only flag: never sent.
    return {key: value for key, value in row.items() if key != HARNESS}


def _fold(
    earlier: Mapping[str, Any], later: Mapping[str, Any], assigned: bool = False
) -> dict[str, Any]:
    """Two consecutive tool result rows as one (G-403).

    Of a result for the SAME call in both, the EARLIER one stands, in its
    position, and the later one is left out (G-387 round 17, decision 7: what
    is sent is the result every outcome reader counts, the first). The same
    call is the same call id, tool name and arguments, the n-th such result
    of a row against the n-th of the earlier one, never the call id alone: a
    provider may give two calls of one step the same id. A later decision for
    an approval still replaces an earlier one (each is then replaced by the
    one that stood, :func:`_as_decided`). The PHP reference's
    ``ToolResultRuns`` folds the same way.
    """
    results: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    decisions: dict[str, dict[str, Any]] = {}

    for row in (earlier, later):
        seen: dict[tuple[str, str, str], int] = {}
        for entry in row["tool_results"]:
            same = (entry["tool_call_id"], entry["tool_name"], _canonical(entry["args"]))
            seen[same] = seen.get(same, 0) + 1
            if assigned:
                # Already one result per call (:func:`_assigned`).
                results[(same[0], same[1], same[2], len(results))] = entry
            else:
                results.setdefault((same[0], same[1], same[2], seen[same]), entry)

    for decision in [*earlier["tool_approval_responses"], *later["tool_approval_responses"]]:
        decisions[decision["approval_id"]] = decision

    return tool_result_row(list(results.values()), list(decisions.values()))


def _canonical(value: Any) -> str:
    """The arguments as one canonical string: sorted keys, no whitespace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _decision(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "approval_id": _text(value.get("approval_id")),
        "approved": value.get("approved") is True,
        "reason": _nullable_text(value.get("reason")),
    }


def _dicts(value: object) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _text(value: object) -> str:
    if isinstance(value, str):
        return value

    return "" if value is None else json.dumps(value)


def _nullable_text(value: object) -> str | None:
    return value if isinstance(value, str) else None
