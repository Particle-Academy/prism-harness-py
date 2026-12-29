"""The rows a run writes to a thread, in the shape the PHP reference stores.

prism-harness stores Prism's own messages: an assistant turn carries its tool
calls (arguments and provider ids included), its provider state and its
approval requests; a tool result turn carries every result of a step and any
approval decisions. These builders write exactly that, with the row's ``type``
beside it, so a thread written here reads the same as one written there.
prism-parity's ``harness-thread-rows`` corpus pins it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from prism_harness.blank_text import is_empty
from prism_harness.errors import HarnessError
from prism_harness.tool_arguments import _has_lone_surrogate, usable_arguments

__all__ = [
    "REPEATED_CALL_ID",
    "REPLACED_BY_LATER_STEP",
    "ToolCallInput",
    "assistant_row",
    "thread_view",
    "tool_result_entry",
    "tool_result_row",
]


class StoredRow(Protocol):
    """A stored row as the readers here need it (a :class:`ThreadMessage`)."""

    @property
    def position(self) -> int: ...

    @property
    def message(self) -> dict[str, Any]: ...

    @property
    def run_id(self) -> str | None: ...

    @property
    def harness(self) -> bool: ...

    @property
    def recorded_as(self) -> str | None: ...


@dataclass(frozen=True)
class _Row:
    position: int
    message: dict[str, Any]
    run_id: str | None = None
    harness: bool = False
    recorded_as: str | None = None


def _stored(
    rows: Sequence[Mapping[str, Any]], stored: Sequence[StoredRow] | None
) -> Sequence[StoredRow]:
    """The rows with what was stored beside them. Rows given alone are read as
    a host's (no run, not the harness's), position by position from 1."""
    if stored is not None:
        return stored
    return [_Row(index + 1, dict(row)) for index, row in enumerate(rows)]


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


#: How unusable arguments are STORED and shown (G-387 round 18, thr-0055;
#: the reference core's ``ToolCall::UNUSABLE_ARGUMENTS_RECORD``, spelled the
#: same): a text no JSON reader accepts, repaired or not, beside
#: ``arguments_malformed: true``. The model's own text is never kept, and the
#: record fails closed if it is ever read back into a call.
UNUSABLE_ARGUMENTS_RECORD = "]"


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


#: What the model reads where a tool returned something no request can hold.
UNWRITABLE_RESULT = (
    "The tool ran, but its result could not be written as JSON, so it is not shown. "
    "Running it again may repeat what it did."
)


#: What the model reads for a stored result no request can hold. The row does not
#: say whether the call ran.
UNWRITABLE_STORED_RESULT = (
    "The stored result of this call cannot be written as JSON, so it is not shown. "
    "The call may have run, and running it again may repeat what it did."
)


def what_a_tool_said(text: str) -> str:
    """A tool's own text, unless it holds half a character, which is not valid UTF-8."""
    return UNWRITABLE_RESULT if _has_lone_surrogate(text) else text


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


def thread_view(
    rows: Sequence[Mapping[str, Any]],
    stored: Sequence[StoredRow] | None = None,
) -> list[dict[str, Any]]:
    """The thread as the model is shown it.

    Given ``stored`` (the :class:`ThreadMessage` rows the rows came from), it is
    the runtime's replay: marks the harness itself recorded are honoured, so a
    replaced step's denial row is hidden and a result row is shown in the place
    of the step it answers. Given the rows alone it is the RAW view: every row
    is read as a host's, so no mark is honoured.

    Rows written by 0.1.0 read in today's shape, and a step's tool result
    rows fold into one, consecutive or not (each result is replayed once, in
    the step's segment, the first such row's position). An approval leaves several in a row: the results of the
    calls a stopped step did run, the decisions, and the results written when
    the run resumes. Rows are never rewritten, so all of them stay stored; shown
    to a provider separately, a tool output would go twice. Folded, a result is
    keyed by its tool call id, tool name and arguments (never the id alone; see
    :func:`_fold`), and a later one replaces an earlier one in the earlier
    one's position. A decision is keyed by its approval id, and any DENY
    for an approval is final.
    """
    view: list[dict[str, Any]] = []
    # The view row holding the current step's results: a step's result rows
    # that are not consecutive (a note between them, say) fold into the FIRST,
    # so each result is replayed exactly once, in its own segment.
    segment_results: int | None = None
    # A step's assistant row and its results row in the view, by the step's
    # thread position, for result rows marked with the step they answer.
    current: int | None = None
    steps: dict[int, int] = {}
    answers: dict[int, int] = {}
    entries = _stored(rows, stored)
    marks = _valid_marks(entries)
    interrupted = _open_started(entries)
    # The ids of the provider items the harness's own rows hold: each goes out once.
    items = {
        one
        for row, entry in zip(rows, entries, strict=True)
        if entry.harness and row.get("type") == "assistant"
        for one in _message_item_ids(row.get("additional_content"))
    }

    for index, row in enumerate(rows):
        normalised = _normalise(row, view)

        if normalised is None:
            continue

        if index in interrupted:
            # A started call with no result is answered "interrupted" here,
            # in the request only, never in the store: its real result, when
            # it lands, is its one stored outcome.
            normalised["tool_results"] = [interrupted[index]]

        if (
            normalised["type"] == "assistant"
            and not entries[index].harness
            and not _own_content(normalised)
        ):
            # A client replays provider-native content in place of the row's
            # text and tool calls. On a host's row it is sent only when it is
            # the row's own; otherwise the row is sent as its text and tool
            # calls.
            normalised["additional_content"] = {}

        if normalised["type"] == "assistant" and not entries[index].harness:
            # A copy of a reply holds the reply's own items, and a provider refuses a
            # request with one of them twice: the copy is sent as its text and tool calls.
            own = _message_item_ids(normalised["additional_content"])
            if items.isdisjoint(own):
                items.update(own)
            else:
                normalised["additional_content"] = {}

        if (
            normalised["type"] == "assistant"
            and entries[index].harness
            and calls_of_a_switched_reply(
                normalised["additional_content"], normalised["tool_calls"]
            )[1]
        ):
            # An earlier version stored a reply that switched models, and its
            # content does not say which model made its calls: the step is sent
            # as its text and tool calls.
            normalised["additional_content"] = {}

        if normalised["type"] == "assistant" and not entries[index].harness:
            # A reasoning id or summary on a host row's tool call cannot be
            # checked against the row, and a client sends it back as a
            # reasoning item: it is not sent.
            for call in normalised["tool_calls"]:
                call["reasoning_id"] = None
                call["reasoning_summary"] = None

        if normalised["type"] == "assistant" and normalised["tool_calls"]:
            segment_results = None
            current = entries[index].position
            view.append(normalised)
            steps[current] = len(view) - 1
            continue

        anchor = marks.get(index)
        if normalised["type"] == "tool_result" and anchor is not None and anchor in steps:
            # A result row the harness wrote for a step is shown RIGHT AFTER
            # that step, wherever it landed: after a row recorded while a call
            # ran, or after a later step. A provider requires each tool call
            # to be answered by the turn right after it.
            at = steps[anchor] + 1
            if anchor in answers:
                # The step's results row moves right after the step, with this
                # row folded in, if a row recorded in between pushed it down.
                held = answers.pop(anchor)
                merged = _fold(view.pop(held), normalised)
                # Nothing moves when it was the last row, as in most chats.
                if held < len(view):
                    steps = {k: v - (v > held) for k, v in steps.items()}
                    answers = {k: v - (v > held) for k, v in answers.items()}
                if segment_results is not None and segment_results > held:
                    segment_results -= 1
                elif segment_results == held:
                    segment_results = None
                at = steps[anchor] + 1
            else:
                merged = normalised
            if at < len(view):
                steps = {k: v + (v >= at) for k, v in steps.items()}
                answers = {k: v + (v >= at) for k, v in answers.items()}
            view.insert(at, merged)
            if segment_results is not None and segment_results >= at:
                segment_results += 1
            answers[anchor] = at
            if anchor == current:
                segment_results = at
            continue

        if normalised["type"] == "tool_result" and segment_results is not None:
            view[segment_results] = _fold(view[segment_results], normalised)
        elif normalised["type"] == "tool_result" and view and view[-1]["type"] == "tool_result":
            view[-1] = _fold(view[-1], normalised)
            segment_results = len(view) - 1
        else:
            view.append(normalised)
            if normalised["type"] == "tool_result":
                segment_results = len(view) - 1
        if normalised["type"] == "tool_result" and current is not None:
            answers[current] = segment_results if segment_results is not None else len(view) - 1

    return view


def standing_decision(
    earlier: Mapping[str, Any] | None, later: Mapping[str, Any]
) -> dict[str, Any]:
    """Which of two decisions for one approval stands: any DENY is final, so a
    deny is never lifted, and an approve is revoked by a later deny."""
    if earlier is None:
        return dict(later)
    if earlier.get("approved") is not True:
        return dict(earlier)
    if later.get("approved") is not True:
        return dict(later)
    return dict(earlier)


def decided(rows: Sequence[Mapping[str, Any]], approval_id: str) -> set[bool]:
    """The verdicts the thread already holds for ``approval_id``."""
    view: list[dict[str, Any]] = []
    verdicts: set[bool] = set()
    for row in rows:
        normalised = _normalise(row, view)
        if normalised is None:
            continue
        if normalised["type"] == "tool_result":
            verdicts.update(
                decision["approved"] is True
                for decision in normalised["tool_approval_responses"]
                if decision["approval_id"] == approval_id
            )
        view.append(normalised)
    return verdicts


#: Provider-native keys a client replays that cannot be checked against the
#: row's text and tool calls: reasoning.
_UNCHECKABLE_KEYS = ("thinking", "thinking_signature", "thinking_blocks")


def _own_content(row: Mapping[str, Any]) -> bool:
    """Whether an assistant row's provider-native content is its OWN.

    Its tool items (Anthropic ``content_blocks`` of a ``*tool_use`` type,
    OpenAI ``output_items`` of a ``*_call`` type) are exactly the row's
    ``tool_calls`` by id and name, as a multiset; its text is the row's
    ``content``; and it holds nothing else a client would replay that cannot
    be checked against the row, such as a reasoning item. Content with no
    replayed keys is trivially the row's own.
    """
    extra = row["additional_content"]
    if any(key in extra for key in _UNCHECKABLE_KEYS):
        return False
    calls = sorted((call["id"], call["name"]) for call in row["tool_calls"])
    blocks = extra.get("content_blocks")
    if blocks is not None and not _own_items(
        blocks, row["content"], calls, _anthropic_text, _anthropic_tool
    ):
        return False
    items = extra.get("output_items")
    return items is None or _own_items(items, row["content"], calls, _openai_text, _openai_tool)


def _message_item_ids(content: object) -> set[str]:
    """The ids of the OpenAI message items a row holds. A tool item goes by its call."""
    held = content.get("output_items") if isinstance(content, dict) else None
    return {
        item["id"]
        for item in (held if isinstance(held, list) else [])
        if isinstance(item, dict)
        and item.get("type") == "message"
        and isinstance(item.get("id"), str)
        and item["id"] != ""
    }


def _own_items(
    items: object,
    content: str,
    calls: list[tuple[str, str]],
    text_of: Callable[[dict[str, Any]], str | None],
    tool_of: Callable[[dict[str, Any]], tuple[str, str] | None],
) -> bool:
    if not isinstance(items, list):
        return False
    texts: list[str] = []
    tools: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            return False
        text = text_of(item)
        tool = tool_of(item) if text is None else None
        if text is None and tool is None:
            return False
        if text is not None:
            texts.append(text)
        if tool is not None:
            tools.append(tool)
    return "".join(texts) == content and sorted(tools) == calls


def _anthropic_text(block: dict[str, Any]) -> str | None:
    text = block.get("text")
    return text if block.get("type") == "text" and isinstance(text, str) else None


def _anthropic_tool(block: dict[str, Any]) -> tuple[str, str] | None:
    if str(block.get("type", "")).endswith("tool_use"):
        return (_text(block.get("id")), _text(block.get("name")))
    return None


def _openai_text(item: dict[str, Any]) -> str | None:
    if item.get("type") != "message" or not isinstance(item.get("content"), list):
        return None
    parts = item["content"]
    if not all(
        isinstance(p, dict) and p.get("type") == "output_text" and isinstance(p.get("text"), str)
        for p in parts
    ):
        return None
    return "".join(p["text"] for p in parts)


def _openai_tool(item: dict[str, Any]) -> tuple[str, str] | None:
    if str(item.get("type", "")).endswith("_call"):
        return (_text(item.get("id")), _text(item.get("name")))
    return None


def approval_run_steps(
    rows: Sequence[Mapping[str, Any]], stored: Sequence[StoredRow] | None = None
) -> int | None:
    """Model steps the run paused at the transcript tail has already taken.

    An empty prompt continues the turn: a run that pauses for a person and is
    resumed is the SAME run, so its step limit continues rather than starting
    again, and a resume that ended the run out of steps leaves it out of
    steps, however many empty sends follow. None when the turn has no step yet.
    Counted from the stored rows (one assistant row per model step since the
    turn's user row), so the count survives a reload, a different worker and a
    deploy, with no extra state.
    """
    steps = 0
    for row in reversed(rows):
        if row.get("type") == "user":
            break
        if row.get("type") == "assistant":
            steps += 1
    return steps or None


def approval_tool_scope(
    rows: Sequence[Mapping[str, Any]], stored: Sequence[StoredRow] | None = None
) -> tuple[list[str], bool] | None:
    """Stored approval authority, separate from the provider replay view.

    The tools the paused step was offered, for the step a resume resolves:
    the last step with tool calls, when it is not superseded and still waits
    on at least one of its approval requests. None otherwise.
    """
    entries = _stored(rows, stored)
    steps, superseded = _thread_steps(entries)
    if not steps or superseded[-1]:
        return None
    position, assistant, _ = steps[-1]
    own = own_approvals(entries)
    requests = [r for r in assistant.get("tool_approval_requests", []) if r["approval_id"] in own]
    if not requests:
        return None
    results = _paired(steps)[-1]
    if all(
        index is not None and index in results
        for request, index in paired_requests(assistant)
        if request["approval_id"] in own
    ):
        return None
    raw = next(entry.message for entry in entries if entry.position == position)
    scope = raw.get("harness_tool_names")
    if isinstance(scope, list) and all(
        isinstance(name, str) and name not in ("", "*") for name in scope
    ):
        return list(dict.fromkeys(scope)), False
    _, decisions = step_answers(rows, stored)
    approved_calls = {
        request["tool_call_id"]
        for request in requests
        if decisions.get(request["approval_id"], {}).get("approved") is True
    }
    names = [
        call["name"]
        for call in assistant.get("tool_calls", [])
        if call.get("id") in approved_calls
        and isinstance(call.get("name"), str)
        and call["name"] not in ("", "*")
    ]
    return list(dict.fromkeys(names)), True


def _cannot_be_used(call: Mapping[str, Any]) -> bool:
    """Whether a stored call's arguments are flagged as unusable, or are no map of named
    values."""
    flagged = call.get("arguments_malformed") is True
    return flagged or usable_arguments(call.get("arguments")) is None


def unusable_stored_calls(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """The ids of stored calls whose arguments cannot be used.

    Read from the rows as written, because the thread view has already replaced
    such arguments with none, and an approved call must not run on an empty set
    nobody sent.
    """
    return {
        _text(call.get("id"))
        for row in rows
        if row.get("type") == "assistant"
        for call in _dicts(row.get("tool_calls"))
        if usable_arguments(call.get("arguments")) is None
    }


#: The result every gated call of a step with a repeated call id is given
#:, identical in every language.
REPEATED_CALL_ID = "Tool call was not run because another call in this step has the same id"


def call_again(tool: str) -> str:
    """The result of a call that did not run because its step has more than one
    call without an id: no decision could name which of them it is for."""
    return (
        "Not run: this step has more than one call without an id. "
        f"Call {tool} again, in a reply of its own."
    )


def not_for_the_application(tool: str) -> str:
    """The result of a call whose approval would expire at once: nobody is asked."""
    return (
        f"Not run: it is not clear that this call to {tool} is for this application to run. "
        "Call the tool again if it is still needed."
    )


def refused_in_step(reasons: Sequence[str]) -> str:
    """The result of such a call when a person refused one of the step's calls
    with a reason. It does not say which call was refused: nothing tells."""
    if len(reasons) == 1:
        return f"Not run: the person refused a call in this step. Their reason: {reasons[0]}"
    return f"Not run: the person refused calls in this step. Their reasons: {'; '.join(reasons)}"


def several_without_an_id(assistant: Mapping[str, Any]) -> bool:
    """Whether more than one of a stored step's calls has no id."""
    calls = _dicts(assistant.get("tool_calls"))
    return sum(is_empty(_text(call.get("id"))) for call in calls) > 1


def several_with_an_empty_id(assistant: Mapping[str, Any]) -> bool:
    """Whether the id of more than one of a stored step's calls is missing or empty.
    An id of invisible characters is an id."""
    calls = _dicts(assistant.get("tool_calls"))
    return sum(_text(call.get("id")) == "" for call in calls) > 1


def has_its_own_id(assistant: Mapping[str, Any], call_id: str) -> bool:
    """Whether one call of a stored step has this id, and no other."""
    ids = [_text(call.get("id")) for call in _dicts(assistant.get("tool_calls"))]
    return ids.count(call_id) == 1


def questions_that_name_no_call(assistant: Mapping[str, Any], own: Container[str]) -> int:
    """How many of the questions in ``own`` name an id that no call of the step has."""
    return sum(
        index is None and request["approval_id"] in own
        for request, index in paired_requests(assistant)
    )


def repeats_call_ids(assistant: Mapping[str, Any]) -> bool:
    """Whether a tool call id repeats among one step's calls (an empty or
    missing id counts), or an ``approval_id`` among its approval requests.

    Such a step cannot say which decision answers which call, so none of its
    gated calls runs. Several requests for one call stop that call alone
    (:func:`unclear_answers`).
    """
    ids = [_text(call.get("id")) for call in _dicts(assistant.get("tool_calls"))]
    requests = _dicts(assistant.get("tool_approval_requests"))
    approvals = [_text(request.get("approval_id")) for request in requests]
    return len(set(ids)) != len(ids) or len(set(approvals)) != len(approvals)


def is_no_call(call_id: object, name: object, arguments: object) -> bool:
    """Whether a call has no id, no name and no arguments: there is nothing to run or answer."""
    return call_id in (None, "") and name in (None, "") and arguments in (None, "", "{}", {}, [])


def calls_of_a_switched_reply(
    content: Mapping[str, Any], calls: Sequence[Mapping[str, Any]]
) -> tuple[set[int], set[int]]:
    """Of a reply whose content holds an Anthropic ``fallback`` block, the places
    of the calls the model that declined the turn made, and of those the content
    does not say it of.

    A call is the declining model's when its ``tool_use`` block stands before the
    last ``fallback`` block, and the serving model's when it stands after it. A
    call with no block of its own can be either's. Both are empty for a reply
    that did not switch models.
    """
    blocks = _dicts(content.get("content_blocks"))
    switch = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    if switch == -1:
        return set(), set()
    # From the last block and the last call back: where a block before the switch
    # and one after it are alike, the last call is the later block's.
    uses = [
        i
        for i, block in enumerate(blocks)
        if block.get("type") == "tool_use" and isinstance(block.get("id"), str)
    ][::-1]
    block_of: dict[int, int] = {}

    def match(with_arguments: bool) -> None:
        def key(item: Mapping[str, Any], arguments: str) -> tuple[object, object, str]:
            given = _canonical(usable_arguments(item.get(arguments)) or {})
            return item.get("id"), item.get("name"), given if with_arguments else ""

        waiting: dict[tuple[object, object, str], list[int]] = {}
        for place, call in enumerate(calls):
            if place not in block_of:
                waiting.setdefault(key(call, "arguments"), []).append(place)
        taken = set(block_of.values())
        for index in uses:
            places = [] if index in taken else waiting.get(key(blocks[index], "input"), [])
            if places:
                block_of[places.pop()] = index

    match(True)
    match(False)
    declined = {place for place, index in block_of.items() if index < switch}
    return declined, set(range(len(calls))) - set(block_of)


def without_declined_blocks(content: Mapping[str, Any]) -> dict[str, Any]:
    """The content without the ``tool_use`` blocks before its last ``fallback``
    block, which no request sends."""
    blocks = content["content_blocks"]
    kinds = [block.get("type") if isinstance(block, dict) else None for block in blocks]
    switch = max(i for i, kind in enumerate(kinds) if kind == "fallback")
    kept = [b for i, b in enumerate(blocks) if i > switch or kinds[i] != "tool_use"]
    return {**content, "content_blocks": kept}


def paired_requests(assistant: Mapping[str, Any]) -> list[tuple[dict[str, Any], int | None]]:
    """Each approval request of one step with the index of the call it was
    issued for, or None.

    Paired by position: a request takes the first call, in call order, that
    has its ``tool_call_id`` and no request yet. The harness issues requests
    in call order, so with repeated ids every call still gets its own request,
    never the last one issued under that id.
    """
    calls = _dicts(assistant.get("tool_calls"))
    taken: set[int] = set()
    pairs: list[tuple[dict[str, Any], int | None]] = []
    for request in _dicts(assistant.get("tool_approval_requests")):
        wanted = _text(request.get("tool_call_id"))
        index = next(
            (
                i
                for i, call in enumerate(calls)
                if i not in taken and _text(call.get("id")) == wanted
            ),
            None,
        )
        if index is not None:
            taken.add(index)
        pairs.append((request, index))
    return pairs


def asked_calls(assistant: Mapping[str, Any], answered: Container[int]) -> dict[int, str]:
    """The calls of one step that a person was asked about, by call index, each
    with an approval id of its own.

    A request names its call by id only. When calls share an id, the requests
    belong to those that have no result: a call nobody was asked about ran at
    once and has one. With more such calls than requests, nothing tells which
    of them ran and lost its result, so none of them is counted as asked.
    """
    calls = _dicts(assistant.get("tool_calls"))
    asked: dict[int, str] = {}
    waiting: dict[str, list[str]] = {}
    for request in _dicts(assistant.get("tool_approval_requests")):
        waiting.setdefault(_text(request.get("tool_call_id")), []).append(request["approval_id"])
    for call_id, approvals in waiting.items():
        own = [i for i, call in enumerate(calls) if _text(call.get("id")) == call_id]
        if len(own) > 1:
            own = [i for i in own if i not in answered]
            if len(own) > len(approvals):
                continue
        asked.update(zip(own, approvals, strict=False))
    return asked


#: The result of a call that did not run because more than one question could be
#: about it.
UNCLEAR_ANSWER = (
    "Not run: this call has more than one question, so it is not clear which answer belongs to it."
)


#: The result of a call that did not run because a question or an answer stored
#: for its step has a shape nobody can read: it could be a no to this call.
UNREADABLE_ANSWER = (
    "Not run: a question or an answer stored for this step cannot be read, "
    "so it is not clear whether this call may run."
)


def _all_readable(value: object, key: str, *, may_lack_it: bool = False) -> bool:
    """Whether each question or answer in a stored list says which one it is.

    Nothing at all is a list without any. An id is text or a number. In the rows
    of 0.1.0, which name a call by its own id, it may be missing.
    """
    if value is None or value in ("", [], {}):
        return True
    return isinstance(value, list) and all(
        isinstance(item, dict)
        and (
            isinstance(item.get(key), (str, int, float))
            and not isinstance(item.get(key), bool)
            or (may_lack_it and item.get(key) is None)
        )
        for item in value
    )


def _no_to_any_question(answer: Mapping[str, Any]) -> bool:
    """Whether a stored answer is a no whose approval id is missing, or holds nothing
    a person sees. It could be meant for every question of the step."""
    approval_id = _text(answer.get("approval_id"))
    return answer.get("approved") is not True and _seen_part(approval_id) == ""


#: The type a stored entry that is no object is shown with. It may have been an answer.
UNREADABLE_ENTRY = "harness_unreadable"

#: The type a row of the application reads as when it is nothing but a copy of earlier
#: calls: no row for any reader, never sent. Never stored.
COPIED_ROW = "harness_copied_row"


def _noes_elsewhere(
    row: Mapping[str, Any], step: int | None, askers: Mapping[str, StoredRow]
) -> list[Mapping[str, Any]]:
    """The noes a row holds where no answer is read: in the list of any row but a
    result row, and on any row but an answer row, when it has an approval id. A no to a
    question that a turn before the step asked is about that turn."""
    kind = row.get("type")
    said: list[Mapping[str, Any]] = []
    if kind != "tool_result":
        answers = _dicts(row.get("tool_approval_responses"))
        said = [answer for answer in answers if answer.get("approved") is not True]
    if kind != "tool_approval_response" and "approval_id" in row:
        said += [row] if row.get("approved", True) is not True else []
    return [
        no
        for no in said
        if step is None
        or (asker := askers.get(_text(no.get("approval_id")))) is None
        or asker.position >= step
    ]


def _steps_with_an_unreadable_answer(entries: Sequence[StoredRow]) -> dict[int, list[Any]]:
    """The positions of the steps with a question, or an answer after them, that
    cannot be read. It names no call, so it could be about each of the step. With each
    come the noes that stand where no answer is read."""
    found: dict[int, list[Any]] = {}
    step: int | None = None
    askers = _asking_steps(entries)
    for entry in entries:
        row, readable = entry.message, True
        kind = row.get("type")
        if kind == "assistant":
            if _dicts(row.get("tool_calls")):
                step = entry.position
            questions = row.get("tool_approval_requests")
            readable = _all_readable(questions, "approval_id") and all(
                item.get("tool_call_id") is None or _all_readable([item], "tool_call_id")
                for item in _dicts(questions)
            )
        elif kind == "tool_result":
            answers = row.get("tool_approval_responses")
            readable = _all_readable(answers, "approval_id") and not any(
                map(_no_to_any_question, _dicts(answers))
            )
        elif kind == "tool_approval_request":
            readable = _all_readable(row.get("approvals"), "id", may_lack_it=True)
        elif kind == "tool_approval_response":
            readable = _all_readable([row], "approval_id", may_lack_it=True)
            readable = readable and not _no_to_any_question(row)
        elif kind not in (*SUPERSEDING, "system"):
            # A row of no kind the harness knows, whose answers nobody reads.
            readable = (
                kind != UNREADABLE_ENTRY
                and row.get("tool_approval_responses") in (None, "", [], {})
                and row.get("approved", True) is True
            )
        noes: list[Mapping[str, Any]] = []
        if kind != "user":
            # A user row replaces the step, whatever else it holds.
            unread = None if kind == "tool_result" else row.get("tool_approval_responses")
            readable = readable and _all_readable(unread, "approval_id")
            noes = _noes_elsewhere(row, step, askers)
        if (noes or not readable) and step is not None:
            found.setdefault(step, []).extend(noes)
    return found


#: The characters left out at both ends of an id to compare it with another one,
#: as ranges, first and last included. The same list in every language.
_UNSEEN_AT_THE_ENDS = (
    (0x0000, 0x0020),
    (0x007F, 0x00A0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2028),
    (0x2029, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x115F),
    (0x1160, 0x1160),
    (0x17B4, 0x17B4),
    (0x17B5, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
    (0x2800, 0x2800),
    (0x1D159, 0x1D159),
)


def _is_unseen(character: str) -> bool:
    code = ord(character)
    return any(first <= code <= last for first, last in _UNSEEN_AT_THE_ENDS)


def _seen_part(value: str) -> str:
    """The value without the unseen characters at both ends. One that is not
    well-formed text is like no other, and stays whole."""
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        return value
    start, end = 0, len(value)
    while start < end and _is_unseen(value[start]):
        start += 1
    while end > start and _is_unseen(value[end - 1]):
        end -= 1
    return value[start:end]


#: A number as JSON writes it: some writers store an id that is one as ``5``,
#: others as ``5.0``.
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _looks_like(value: str) -> str:
    """What two ids have in common that a person or a store could take for the
    same one: the seen part, and of a number its value however it is written."""
    seen = _seen_part(value)
    if _NUMBER.fullmatch(seen):
        number = float(seen)
        if math.isfinite(number):
            return str(number + 0.0)
    return seen


def _unclear_questions(assistant: Mapping[str, Any]) -> dict[str, list[str]]:
    """The approval ids of the questions that could be about a call, by the id
    of the call, where it is not clear that one alone is: several name it, or
    one that names no call has an id that looks the same."""
    uses = Counter(call["id"] for call in assistant["tool_calls"])
    exact: dict[str, list[tuple[int, str]]] = {}
    strays: dict[str, list[tuple[int, str]]] = {}
    for at, request in enumerate(assistant["tool_approval_requests"]):
        named, question = request["tool_call_id"], (at, request["approval_id"])
        if named in uses:
            exact.setdefault(named, []).append(question)
        else:
            strays.setdefault(_looks_like(named), []).append(question)
    found: dict[str, list[str]] = {}
    for call_id, times in uses.items():
        own = exact.get(call_id, [])
        alike = strays.get(_looks_like(call_id), []) if strays else []
        if times == 1 and (alike or len(own) > 1):
            found[call_id] = [approval_id for _, approval_id in sorted([*own, *alike])]
    return found


def _unclear_answers(
    assistant: Mapping[str, Any],
    own: Container[str],
    decisions: Mapping[str, Mapping[str, Any]],
    nothing_said: str,
    one_no: str,
) -> dict[str, str | None]:
    """:func:`unclear_answers` of one step. ``own`` are the approval ids it was
    the first to ask for. ``nothing_said`` is the text when no answer has a
    reason, ``one_no`` when the only question got a no without one."""
    texts: dict[str, str | None] = {}
    for call_id, questions in _unclear_questions(assistant).items():
        given = [decisions[each] for each in questions if each in own and each in decisions]
        refusals = [d for d in given if not d["approved"]]
        reasons = dict.fromkeys(d["reason"] for d in refusals if d["reason"])
        if reasons:
            texts[call_id] = "; ".join(reasons)
        elif len(questions) == 1:
            texts[call_id] = one_no if refusals else None
        else:
            texts[call_id] = nothing_said if given else None
    return texts


def _may_be_one_number(one: str, other: str) -> bool:
    """Whether two ids are numbers that could be the same one, at least one of them
    written in a form that can have lost digits. Two whole numbers are told apart."""
    if not (_NUMBER.fullmatch(one) and _NUMBER.fullmatch(other)):
        return False
    whole = all(each.lstrip("-").isdigit() for each in (one, other))
    return not whole and math.isfinite(float(one)) and float(one) == float(other)


def _may_be_one_id(one: str, other: str) -> bool:
    """Whether a no under one of two ids can be meant for the other: they are the same but
    for the unseen characters at their ends, or one number in two forms. Two whole numbers
    are compared as they stand."""
    seen, given = _seen_part(one), _seen_part(other)
    return seen == given or _may_be_one_number(seen, given)


def _refused_before_asked(messages: Sequence[StoredRow], position: int) -> set[str]:
    """The approval ids with a no behind the step at ``position`` that was stored before
    any question under that id."""
    asked: set[str] = set()
    found: set[str] = set()
    for entry in messages:
        row, kind = entry.message, entry.message.get("type")
        if kind == "assistant":
            questions = _dicts(row.get("tool_approval_requests"))
            asked |= {_text(each.get("approval_id")) for each in questions}
        elif kind == "tool_approval_request":
            asked |= {_text(each.get("id")) for each in _dicts(row.get("approvals"))}
        if entry.position > position:
            said = _standing_decisions([entry]).items()
            found |= {key for key, each in said if not each["approved"] and key not in asked}
    return found


def _answered_in_time(
    messages: Sequence[StoredRow], position: int, questions: Sequence[Mapping[str, Any]]
) -> set[str]:
    """The approval ids of those of ``questions``, asked in or behind the step at
    ``position``, that are about a call of an earlier step and were answered before the
    conversation went on. Such an answer is about that earlier call alone."""
    earlier = {
        each
        for at, step, _ in _thread_steps(messages)[0]
        if at < position
        for call in step["tool_calls"]
        for each in (call["id"], call["result_id"] or "")
        if _seen_part(each)
    }
    went_on = next(
        (
            entry.position
            for entry in messages
            if entry.position > position and entry.message.get("type") in SUPERSEDING
        ),
        None,
    )
    in_time = decided_since(
        [entry for entry in messages if went_on is None or entry.position < went_on], position
    )
    return {
        question["approval_id"]
        for question in questions
        if question["tool_call_id"] in earlier and question["approval_id"] in in_time
    }


def unclear_answers(
    messages: Sequence[StoredRow], position: int, decisions: Mapping[str, Mapping[str, Any]]
) -> dict[str, str | None]:
    """The calls of the step at ``position``, by id, that do not run because it
    is not clear which answer belongs to them, each with the text the model
    reads: a person's reason when there is one. None when nobody answered, or
    when the only answer is a yes to a question that names no call.

    A question that names no call exactly could be about every call whose id is
    the same without the unseen characters at its ends, or is the same number
    written otherwise. This comparison only stops a call: an answer belongs to a
    call by the id as it is. A call whose id another call has is not among these.
    A no stops a call in the same way when only its approval id looks the same, but two
    whole numbers are compared as they stand then.

    Where a question or an answer of the step cannot be read, this is every call, and
    so it is where a no is about a question that names no call, or names nothing of the
    conversation. One under the id of a call is about that call, and one under an id
    answered before the step is about that older question.

    A question and a no can name a call by its second id too: the no stops each call with
    that id, and the question makes the call's own answer unclear. A question that names
    no call holds each call with a yes, whatever is answered to it. One about a call of
    an earlier step holds only until it is answered, and for good once a message or a
    model's answer is stored first. A yes lets no call run when a no under its id was
    stored before the question, nor when its id and that of another question, of this
    step or an earlier one, can be the same number.
    """
    assistant = next(step for at, step, _ in _thread_steps(messages)[0] if at == position)
    marked = any(entry.position == position and entry.harness for entry in messages)
    nothing_said = UNCLEAR_ANSWER if marked else INTERRUPTED
    one_no = "User denied tool execution" if marked else INTERRUPTED
    own = own_approvals_of(messages, position)
    texts = _unclear_answers(assistant, own, decisions, nothing_said, one_no)
    uses = Counter(call["id"] for call in assistant["tool_calls"])
    questions = assistant["tool_approval_requests"]
    calls = {_looks_like(call_id) for call_id in uses}
    here = {*uses, *(question["approval_id"] for question in questions)}
    # The calls by their second id. Only a question and a no name a call by it.
    second: dict[str, set[tuple[str, str]]] = {}
    for call in assistant["tool_calls"]:
        other = call["result_id"] or ""
        if _seen_part(other) and other != call["id"]:
            second.setdefault(_looks_like(other), set()).add((call["id"], other))
    others = [
        question
        for question in questions
        if question["approval_id"] in own and _looks_like(question["tool_call_id"]) not in calls
    ]
    of_no_call = [each for each in others if _looks_like(each["tool_call_id"]) not in second]
    if of_no_call:
        elsewhere = _answered_in_time(messages, position, of_no_call)
        of_no_call = [each for each in of_no_call if each["approval_id"] not in elsewhere]
    names_nothing = any(
        decisions.get(each["approval_id"], {}).get("approved") is False for each in of_no_call
    )
    approved = {
        question["tool_call_id"]: question["approval_id"]
        for question in questions
        if question["approval_id"] in own
        and uses[question["tool_call_id"]] == 1
        and decisions.get(question["approval_id"], {}).get("approved") is True
    }
    # The calls held one by one, each with the reasons of the noes about it.
    held: dict[str, list[str]] = {call_id: [] for call_id in approved if of_no_call}
    # What a call reads that a question or a no names by its second id, when no no has a reason.
    unexplained: dict[str, str] = {}
    for question in others:
        answer = decisions.get(question["approval_id"])
        refusal = None if answer is None or answer["approved"] else answer
        for call_id, _ in second.get(_looks_like(question["tool_call_id"]), ()):
            if refusal is not None or call_id in approved:
                held.setdefault(call_id, []).append((refusal["reason"] or "") if refusal else "")
                asked = any(each["tool_call_id"] == call_id for each in questions)
                unexplained[call_id] = nothing_said if asked else one_no
    before = _standing_decisions([entry for entry in messages if entry.position < position])
    # A no under an id that nobody was asked under, and that looks like the id of a
    # question of this step, or of its call, stops the call of that question.
    known = _asking_steps(messages)
    early = _refused_before_asked(messages, position) if second else set()
    strays: list[tuple[str, str | None]] = []
    for key, decision in decisions.items():
        if decision["approved"] or (key in known and key not in early):
            continue
        # It stops each call with that second id, also where another call has it as its own.
        about = {
            each for each, other in second.get(_looks_like(key), ()) if _may_be_one_id(key, other)
        }
        for each in about:
            held.setdefault(each, []).append(decision["reason"] or "")
            unexplained.setdefault(each, one_no)
        if key not in known:
            strays.append((key, decision["reason"]))
            names = about or any(_may_be_one_id(key, each) for each in here)
            names_nothing |= not names and key not in before
    for request in questions if strays else ():
        approval, call_id = request["approval_id"], request["tool_call_id"]
        alike = [
            *(why for key, why in strays if _may_be_one_id(key, approval)),
            *(why for key, why in strays if _seen_part(call_id) and _may_be_one_id(key, call_id)),
        ]
        if not alike or approval not in own or uses[call_id] != 1:
            continue
        reason, answer = texts.get(call_id), decisions.get(approval)
        if reason in (None, nothing_said, one_no):
            reason = answer["reason"] if answer is not None and not answer["approved"] else None
        told = "; ".join(dict.fromkeys(r for r in (reason, *alike) if r))
        texts[call_id] = told or (one_no if answer is None or answer["approved"] else DENIED)
    unread = _steps_with_an_unreadable_answer(messages)
    each_call = names_nothing or position in unread
    if each_call or held:
        unreadable = UNREADABLE_ANSWER if marked else INTERRUPTED
        noes: dict[str, list[str | None]] = {}
        for request in assistant["tool_approval_requests"]:
            given = decisions.get(request["approval_id"])
            if request["approval_id"] in own and given is not None and not given["approved"]:
                noes.setdefault(request["tool_call_id"], []).append(given["reason"])
        for no in unread.get(position, []):
            # It is about the call it names, by the id of its question or its own.
            named = _text(no.get("approval_id"))
            about = {q["tool_call_id"] for q in questions if q["approval_id"] == named} | {named}
            for call_id in about if _seen_part(named) else ():
                noes.setdefault(call_id, []).append(_nullable_text(no.get("reason")))
        for call in assistant["tool_calls"]:
            if not each_call and call["id"] not in held:
                continue
            said = noes.get(call["id"], [])
            reasons = "; ".join(dict.fromkeys(reason for reason in said if reason))
            plain = DENIED if uses[call["id"]] == 1 else one_no
            given_for_it = "; ".join(dict.fromkeys(filter(None, held.get(call["id"], []))))
            if given_for_it and not marked:
                given_for_it = interrupted_with(given_for_it)
            fallback = given_for_it or unexplained.get(call["id"], unreadable)
            texts[call["id"]] = texts.get(call["id"]) or reasons or (plain if said else fallback)
    # A yes may be for another question when a no under its id was stored before the
    # question, or when its id and another one can be the same number.
    asked_by_then = [each for each, asker in known.items() if asker.position <= position]
    for call_id, approval in approved.items():
        refused_first = not before.get(approval, {"approved": True})["approved"]
        if refused_first or any(
            each != approval and _may_be_one_number(approval, each) for each in asked_by_then
        ):
            texts[call_id] = texts.get(call_id) or nothing_said
    return texts


def step_answers(
    rows: Sequence[Mapping[str, Any]], stored: Sequence[StoredRow] | None = None
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Every result and every decision stored for the last tool-calling turn.

    Read from EVERY tool result row after that turn, whatever rows a host
    recorded between them while an approval was pending.

    The results are in stored order and NOT folded by call id, so each result
    stays with the call it was stored for, also when calls share an id. A
    decision is keyed by its approval id, and any DENY for an approval is
    final, as the thread view folds them. A yes in a row that the harness wrote
    for another step does not count (:func:`_written_for_another`).
    """
    view: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    decisions: dict[str, dict[str, Any]] = {}
    kept = _stored(rows, stored)
    marks = _valid_marks(kept)
    position = 0

    for index, row in enumerate(rows):
        if is_replaced_row(row) and index in marks:
            continue

        normalised = _normalise(row, view)

        if normalised is None:
            continue

        if normalised["type"] == "assistant" and normalised["tool_calls"]:
            entries, decisions, position = [], {}, kept[index].position
        elif normalised["type"] == "tool_result":
            entries.extend(normalised["tool_results"])
            for decision in normalised["tool_approval_responses"]:
                if decision["approved"] and _written_for_another(kept[index], position):
                    continue
                decisions[decision["approval_id"]] = standing_decision(
                    decisions.get(decision["approval_id"]), decision
                )

        if normalised["type"] == "tool_result" and view and view[-1]["type"] == "tool_result":
            view[-1] = _fold(view[-1], normalised)
        else:
            view.append(normalised)

    return entries, decisions


#: The result each gated call of an earlier parked step gets once a later
#: step with tool calls follows it, identical in every language.
REPLACED_BY_LATER_STEP = "Tool call was not run because a later step replaced it"

#: The key on the row holding those results, naming the step they answer by
#: the thread position of its assistant row. A harness-only field: a tool
#: controls its result text, never this key.
REPLACED_STEP = "harness_replaced_step"


#: The rows that supersede a parked step recorded before them.
SUPERSEDING = ("user", "assistant")


#: The key on a resolution row naming the step it answers, by the thread
#: position of the step's assistant row. A harness-only field: a tool
#: controls its result text, never this key. Wherever such a row lands (a step
#: with tool calls may be written while an approved call runs), its results
#: count for that step.
ANSWERS_STEP = "harness_answers_step"


def is_replaced_row(row: Mapping[str, Any]) -> bool:
    return row.get("type") == "tool_result" and isinstance(row.get(REPLACED_STEP), dict)


def _mark(row: Mapping[str, Any]) -> int | None:
    """The step a tool result row's mark names, as written (unchecked)."""
    if row.get("type") != "tool_result":
        return None
    mark = row.get(ANSWERS_STEP)
    if not isinstance(mark, dict):
        mark = row.get(REPLACED_STEP)
    position = mark.get("position") if isinstance(mark, dict) else None
    return position if type(position) is int else None


def _written_for_another(entry: StoredRow, position: int) -> bool:
    """Whether the harness wrote this row for another step than the one at ``position``.

    Beside the results such a row repeats decisions that were stored when its own step
    was resolved. Each stands in a row of its own too, so a yes repeated here is no answer
    to this step, also where the mark is not honoured (:func:`_valid_marks`). A no still
    counts. Without a readable mark, a row with a result is taken for such a row. One
    without a result can be the person's own decision, as the TypeScript harness stores it.
    """
    target = _mark(entry.message)
    if target is None:
        return entry.harness and bool(_dicts(entry.message.get("tool_results")))
    return entry.harness and target != position


def _replaced_by_an_early_version(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` has the shape in which a version before 0.5.4 said that a step
    was replaced. That version stored no sign of who wrote a row, so it counts only
    where every result says so: the most such a row can do is end a call unrun."""
    results = row.get("tool_results")
    return (
        is_replaced_row(row)
        and isinstance(results, list)
        and bool(results)
        and all(
            isinstance(one, Mapping) and one.get("result") == REPLACED_BY_LATER_STEP
            for one in results
        )
        and not row.get("tool_approval_responses")
    )


def _valid_marks(entries: Sequence[StoredRow]) -> dict[int, int]:
    """The rows (by index) whose mark is HONOURED, with the step it names.

    Only a row the harness itself recorded (or one of an early version, see
    :func:`_replaced_by_an_early_version`), whose mark names an EARLIER row
    that is a step with tool calls holding a call with each of the row's
    result's id and tool. Any other mark is ignored, and its row counts for
    the step whose segment holds it, failing closed.
    """
    by_position = {entry.position: entry for entry in entries}
    valid: dict[int, int] = {}
    for index, entry in enumerate(entries):
        target = _mark(entry.message)
        if target is None or target >= entry.position:
            continue
        if not (entry.harness or _replaced_by_an_early_version(entry.message)):
            continue
        step = by_position.get(target)
        if step is None or step.message.get("type") != "assistant":
            continue
        calls = {
            (_text(call.get("id")), _text(call.get("name")))
            for call in _dicts(step.message.get("tool_calls"))
        }
        results = _dicts(entry.message.get("tool_results"))
        started = entry.message.get(STARTED_KEY)
        if isinstance(started, dict):
            meant = {
                _text(question.get("tool_call_id"))
                for question in _dicts(step.message.get("tool_approval_requests"))
                if _text(question.get("approval_id")) == _text(started.get("approval_id"))
            } & {call_id for call_id, _ in calls}
            if meant and _text(started.get("tool_call_id")) not in meant:
                continue  # Its question is about another call: it counts for both.
            results = [
                *results,
                {
                    "tool_call_id": started.get("tool_call_id"),
                    "tool_name": started.get("tool_name"),
                },
            ]
        if not calls or not all(
            (_text(r.get("tool_call_id")), _text(r.get("tool_name"))) in calls for r in results
        ):
            continue
        valid[index] = target
    return valid


def repeatable_results(
    step: Mapping[str, Any], results: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Of the results of a step's calls, those the harness repeats in a row of its own.

    Only one whose id and tool name a call of the step. With any other in it the whole
    row would lose its mark (:func:`_valid_marks`), and the results beside it would count
    for a later step. Such a result stays in the application's own row and is read there.
    """
    calls = {
        (_text(call.get("id")), _text(call.get("name"))) for call in _dicts(step.get("tool_calls"))
    }
    return [one for one in results if (one["tool_call_id"], one["tool_name"]) in calls]


def superseded_at(entries: Sequence[StoredRow], index: int) -> int:
    """The index of the row that SUPERSEDES the step with tool calls at
    ``index``, or -1 while it is not superseded:

    - any later assistant row WITH tool calls, always;
    - a later assistant row without tool calls, or a user row, recorded
      OUTSIDE the runs that own the step: the run the harness recorded it in
      and the runs the harness recorded its results in. Rows the runtime
      writes inside those runs (a resume's answer) never supersede; a row
      recorded through the public ``Thread.record`` does, whatever run id it
      was given. A row that says an earlier step was replaced holds no result
      of this step: its run does not own the step.

    Rows of any other kind (a system row, a tool result row) never supersede.
    """

    def inside(entry: StoredRow) -> str | None:
        return entry.run_id if entry.harness and isinstance(entry.run_id, str) else None

    owners: set[str] = set()
    own = inside(entries[index])
    if own is not None:
        owners.add(own)
    for at in range(index + 1, len(entries)):
        entry = entries[at]
        message = entry.message
        run = inside(entry)
        if message.get("type") == "assistant" and _dicts(message.get("tool_calls")):
            return at
        if (
            message.get("type") == "tool_result"
            and run is not None
            and _dicts(message.get("tool_results"))
            and not is_replaced_row(message)
        ):
            owners.add(run)
        if message.get("type") in SUPERSEDING and (run is None or run not in owners):
            return at
    return -1


def _thread_steps(
    messages: Sequence[StoredRow],
) -> tuple[list[tuple[int, dict[str, Any], list[dict[str, Any]]]], list[bool]]:
    """Every tool-calling step, by the thread position of its assistant row,
    with the results stored in its SEGMENT (the tool result rows after it, up
    to the next step with tool calls, and the rows written for it under
    ``harness_replaced_step``), and whether each is superseded."""
    view: list[dict[str, Any]] = []
    steps: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []
    indexes: list[int] = []
    written: dict[int, list[dict[str, Any]]] = {}
    marks = _valid_marks(messages)

    for at, stored in enumerate(messages):
        position, row = stored.position, stored.message
        if is_replaced_row(row) and at in marks:
            normalised = _normalise(row, view)
            if normalised is not None:
                written.setdefault(marks[at], []).extend(_occurrences(normalised["tool_results"]))
            continue

        normalised = _normalise(row, view)

        if normalised is None:
            continue

        anchor = marks.get(at)
        if anchor is not None and normalised["type"] == "tool_result":
            written.setdefault(anchor, []).extend(
                _occurrences(_parsed_arguments(row, normalised["tool_results"]))
            )
        if normalised["type"] == "assistant" and normalised["tool_calls"]:
            steps.append((position, normalised, []))
            indexes.append(at)
        elif normalised["type"] == "tool_result" and steps and anchor is None:
            steps[-1][2].extend(_occurrences(_parsed_arguments(row, normalised["tool_results"])))

        if normalised["type"] == "tool_result" and view and view[-1]["type"] == "tool_result":
            view[-1] = _fold(view[-1], normalised)
        else:
            view.append(normalised)

    return [
        (position, assistant, [*entries, *written.get(position, [])])
        for position, assistant, entries in steps
    ], [superseded_at(messages, at) != -1 for at in indexes]


#: The key an entry carries, inside this module only, for its occurrence among
#: identical entries of its own row.
_OCCURRENCE = "_harness_occurrence"


def _occurrences(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each entry with its occurrence among IDENTICAL entries of its row.

    Two identical calls in one step (same id, tool and arguments) get two
    identical results in one row. Counted per occurrence, the second is the
    second call's own result; a later row restating both restates the first
    and the second occurrence, and pairs with nothing.
    """
    seen: list[dict[str, Any]] = []
    tagged: list[dict[str, Any]] = []
    for entry in entries:
        plain = {k: v for k, v in entry.items() if k != _OCCURRENCE}
        tagged.append({**plain, _OCCURRENCE: sum(1 for done in seen if done == plain)})
        seen.append(plain)
    return tagged


def _parsed_arguments(
    row: Mapping[str, Any], entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The entries with each result's arguments PARSED as a call's are.

    Another writer may store a result's arguments as a JSON string; the view
    reads those as none, while a call's stored as a string are parsed. Compared
    in two different forms, a result would never match its own call.
    """
    raw = _dicts(row.get("tool_results"))
    if len(raw) != len(entries):
        return entries
    return [
        {**entry, "args": usable_arguments(stored.get("args")) or {}}
        for entry, stored in zip(entries, raw, strict=True)
    ]


#: The key, in rows read and never stored, of the results with an id of two calls.
_OF_TWO_CALLS = "harness_of_two_calls"

#: The key, in rows read and never stored, on a result that named its call by the second id.
_BY_SECOND_ID = "harness_by_second_id"


class _CallsByTheirIds:
    """Calls by either of their two ids, where a call's own id goes first."""

    def __init__(self, calls: Sequence[dict[str, Any]] = ()) -> None:
        self.calls: list[dict[str, Any]] = []
        self.own: dict[str, list[dict[str, Any]]] = {}
        self.second: dict[str, list[dict[str, Any]]] = {}
        self.add(calls)

    def add(self, calls: Sequence[dict[str, Any]]) -> None:
        for call in calls:
            self.calls.append(call)
            self.own.setdefault(_text(call.get("id")), []).append(call)
            self.second.setdefault(_text(call.get("result_id")), []).append(call)

    def named(self, call_id: str) -> list[dict[str, Any]]:
        if is_empty(call_id):
            return []
        return self.own.get(call_id) or self.second.get(call_id, [])


def _may_hold_a_result(entry: StoredRow) -> bool:
    """Whether this is a row of the application's that can hold a result."""
    row = entry.message
    return (
        not entry.harness
        and row.get("type") == "tool_result"
        and bool(row.get("tool_results") or "result" in row)
    )


def rows_under_own_ids(entries: Sequence[StoredRow]) -> list[dict[str, Any]]:
    """The stored rows, in which each result the application recorded names its call by
    the call's own id. Nothing stored changes.

    On Responses a call has a second id, its result id. A result can name its call by
    either one, and the call's own id goes first. The step a result stands behind goes
    before the earlier ones. A result that could mean two calls of that step, or whose
    two ids name two calls, of one step or of two, is no result of either. Every other
    call of the step that one of its ids names is held too: such results are kept beside
    the row's own. An id that an earlier call has as its own and one of that step as its
    second is of two calls as well, unless the result has two different ids, both of one
    of them.
    """
    rows = [entry.message for entry in entries]
    if not any(map(_may_hold_a_result, entries)):
        return rows
    before, calls = _CallsByTheirIds(), _CallsByTheirIds()
    for at, entry in enumerate(entries):
        row = entry.message
        if row.get("type") == "assistant" and (own := _dicts(row.get("tool_calls"))):
            before.add(calls.calls)
            calls = _CallsByTheirIds(own)
        if not calls.calls or not _may_hold_a_result(entry):
            continue
        listed = row.get("tool_results")
        if isinstance(listed, list):
            read = [(one, *_under_its_own_id(one, calls, before)) for one in listed]
            if any(new is not one or holds for one, new, holds in read):
                rows[at] = {
                    **row,
                    "tool_results": [new for _, new, holds in read if new or not holds],
                    _OF_TWO_CALLS: [one for one, _, holds in read if holds],
                }
        elif not isinstance(row.get("tool_approval_responses"), list):
            # 0.1.0: the row is the result.
            new, holds = _under_its_own_id(row, calls, before)
            if new is None:
                # An answer on the row stays: it can be a no to another call.
                no = {k: row[k] for k in ("approval_id", "approved", "reason") if k in row}
                new = {"type": "tool_result", "tool_results": [], **no}
            rows[at] = {**new, _OF_TWO_CALLS: [{**row, "approval_id": None}]} if holds else new
    return rows


def _under_its_own_id(
    result: Any, calls: _CallsByTheirIds, before: _CallsByTheirIds
) -> tuple[Any, bool]:
    """The result under the own id of the one call it means: unchanged where it has it
    already or names no call, None where it could mean two. And whether an id of it names
    another call of ``calls`` too. The result of an earlier call stands under that call's
    second id where one of ``calls`` has the same own id."""
    if not isinstance(result, dict):
        return result, False
    call_id, other_id = _text(result.get("tool_call_id")), _text(result.get("tool_call_result_id"))
    first, second = calls.named(call_id), calls.named(other_id)
    if is_empty(call_id):
        # The own id of an earlier call can be the second one of a call of this step.
        two = other_id not in calls.own and other_id in before.own and bool(second)
        return (None, True) if two else (result, False)
    if len(calls.own.get(call_id, [])) > 1:
        return result, False  # Calls that share their own id: the whole step is held.
    earlier = [] if call_id in calls.own else before.own.get(call_id, [])
    # Two different ids, both of one earlier call. One text in both places is one id.
    differ = not is_empty(other_id) and other_id != call_id
    both_earlier = differ and any(
        _text(one.get("result_id")) == other_id for one in before.own.get(call_id, [])
    )
    if earlier and both_earlier:
        return result, False  # With both its ids it is that earlier call's.
    # With both ids of one call it is that call's, whatever else has one of them.
    meant = [
        call
        for call in calls.own.get(call_id, [])
        if not is_empty(other_id) and _text(call.get("result_id")) == other_id
    ]
    if not meant:
        named, others = first or before.named(call_id), second or before.named(other_id)
        apart = named and others and not any(call is each for call in named for each in others)
        if apart and not both_earlier:
            return None, True  # Its ids name two calls, of one step or of two.
        if not first and earlier:
            return result, False  # By its own id it is an earlier call's.
        both = [call for call in first if any(call is one for one in second)]
        meant = both or first or second
        shared = call_id if first else other_id
        by_one_id = not both or call_id == other_id
        if meant and by_one_id and shared in before.own and shared not in calls.own:
            # An earlier call's own id, and the second one of a call of this step.
            return None, True
    if not meant:
        # Of an earlier step, where no call has the id as its own.
        meant = before.second.get(call_id, [])
        if len(meant) != 1:
            return result, False
    if len(meant) > 1:
        return None, True
    [call] = meant
    ids = {each for each in (call_id, other_id) if not is_empty(each)}
    holds = any(
        one is not call and ids & {_text(one.get("id")), _text(one.get("result_id"))}
        for one in calls.calls
    )
    given = _canonical(usable_arguments(result.get("args")) or {})
    if _text(call.get("id")) not in ids and given not in (
        "{}",
        _canonical(usable_arguments(call.get("arguments"))),
    ):
        # Calls of two steps can have one second id: the arguments decide.
        fits = [
            one
            for one in before.second.get(_text(call.get("result_id")), [])
            if _text(result.get("tool_name")) in ("", _text(one.get("name")))
            and _canonical(usable_arguments(one.get("arguments"))) == given
        ]
        if len(fits) == 1:
            call, holds = fits[0], True
    own_id, second_id = _text(call.get("id")), call.get("result_id")
    if own_id == call_id:
        return result, holds
    if own_id in calls.own and not any(call is one for one in calls.calls):
        # A call of this step has that own id too, and the result is not that call's.
        own_id = _text(second_id)
    under = {"tool_call_id": own_id, "tool_call_result_id": second_id, _BY_SECOND_ID: True}
    return {**result, **under}, holds


def _of_two_calls(entries: Sequence[StoredRow]) -> list[tuple[int, bool, object]]:
    """The results with an id of two calls, each with the position of its step, and once
    more for each earlier step with a call that has an id of it which is no own id in its
    step, nor the second one of the call it names there. In the form of
    :func:`_unreadable_outcomes`."""
    found: list[tuple[int, bool, object]] = []
    places: dict[str, set[int]] = {}
    here: dict[str, str] = {}
    behind: int | None = None
    for entry in entries:
        row = entry.message
        if row.get("type") == "assistant" and (calls := _dicts(row.get("tool_calls"))):
            behind = entry.position
            here = {_text(call.get("id")): _text(call.get("result_id")) for call in calls}
            for call in calls:
                for each in (_text(call.get("id")), _text(call.get("result_id"))):
                    places.setdefault(each, set()).add(behind)
        elif behind is not None and not entry.harness:
            for one in _dicts(row.get(_OF_TWO_CALLS)):
                ids = {_text(one.get("tool_call_id")), _text(one.get("tool_call_result_id"))}
                # With both ids of a call of this step it means none of an earlier one.
                own = here.get(_text(one.get("tool_call_id")))
                named = {each for each in ids - here.keys() if not is_empty(each)}
                at = {behind}.union(*(places.get(each, set()) for each in named if each != own))
                found += [(position, False, one) for position in sorted(at)]
    return found


def _told_by_order(
    calls: Sequence[Mapping[str, Any]], entries: Sequence[Mapping[str, Any]]
) -> set[tuple[str, str]]:
    """The ids and tools that several calls of a step have, where a stored result has the
    arguments of no call left: 0.5.4 stored them as the tool had left them. No result with
    that id and tool is told by its arguments then: they belong to the calls with both, in
    the order they were first stored. Not where there are more results than calls."""
    found: set[tuple[str, str]] = set()
    for told, uses in Counter((call["id"], call["name"]) for call in calls).items():
        if uses == 1:
            continue
        free = [call["arguments"] for call in calls if (call["id"], call["name"]) == told]
        left = [one["args"] for one in entries if (one["tool_call_id"], one["tool_name"]) == told]
        if len(left) > uses:
            continue
        for exact in (True, False):
            rest: list[Any] = []
            for args in left:
                fits = [
                    i
                    for i, own in enumerate(free)
                    if _canonical(own) == _canonical(args)
                    or (not exact and _same_numbers(own, args))
                ]
                if fits:
                    del free[fits[0]]
                else:
                    rest.append(args)
            left = rest
        if left:
            found.add(told)
    return found


def _paired(
    steps: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    by_order: Container[tuple[str, str]] = (),
) -> list[dict[int, dict[str, Any]]]:
    """Each stored result paired with the ONE call it answers, by step and
    call index.

    A result counts ONLY for the calls of the step whose segment it sits in,
    never for another step's. Inside the segment it ends the first unanswered
    call, in call order, with its id, tool name and exactly its arguments; else
    the first with those where only whole numbers are written otherwise; else the
    first with its id and tool name; else the first with its id alone (written
    without a name, by another writer, or with lossy arguments). So a call
    with such a result reads as answered and is not started for its approval, and
    an earlier step's unanswered gated calls get the replaced-step denial.

    An entry identical to one already paired in its own step, AND the same
    occurrence among identical entries of its row, is the same result restated
    by a later row, and pairs with nothing. Two identical calls' results are
    the first and the second occurrence, and each pairs with its own call.

    The arguments of a result whose id and tool are in ``by_order`` are not looked at
    (:func:`_told_by_order`).
    """

    def same(call: Mapping[str, Any], entry: Mapping[str, Any], exact: int) -> bool:
        return (
            _text(call.get("id")) == _text(entry.get("tool_call_id"))
            and (exact < 1 or _text(call.get("name")) == _text(entry.get("tool_name")))
            and (exact < 2 or _same_numbers(call.get("arguments"), entry.get("args")))
            and (exact < 3 or _canonical(call.get("arguments")) == _canonical(entry.get("args")))
        )

    calls = [_dicts(assistant.get("tool_calls")) for _, assistant, _ in steps]
    paired: list[dict[int, dict[str, Any]]] = [{} for _ in steps]

    def first(step: int, entry: Mapping[str, Any], exact: int) -> int | None:
        told = _text(entry.get("tool_call_id")), _text(entry.get("tool_name"))
        if exact > 1 and told in by_order:
            return None
        return next(
            (
                i
                for i, call in enumerate(calls[step])
                if i not in paired[step] and same(call, entry, exact)
            ),
            None,
        )

    for step, (_, _, entries) in enumerate(steps):
        left: list[dict[str, Any]] = []
        for entry in entries:
            if any(dict(entry) == done for done in paired[step].values()):
                continue
            index = first(step, entry, 3)
            if index is None:
                left.append(dict(entry))
            else:
                paired[step][index] = dict(entry)
        for entry in left:
            if any(entry == done for done in paired[step].values()):
                continue
            index = first(step, entry, 2)
            if index is None:
                index = first(step, entry, 1)
            if index is None:
                index = first(step, entry, 0)
            if index is not None:
                paired[step][index] = entry

    # The occurrence decided restatement; the results handed back are plain.
    for results in paired:
        for index, entry in results.items():
            results[index] = {k: v for k, v in entry.items() if k != _OCCURRENCE}
    return paired


#: What a call with no stored result reads when the harness does not know that
#: it never started, identical in every language. Made for the request, never
#: stored: the call's own result, when it lands, is its one stored outcome.
INTERRUPTED = "Tool call has no stored result, it may have run"

#: What a call reads when a result is stored that could be its own or another call's.
MAY_BE_ANOTHERS = "Tool call was interrupted, it may have run"

#: What an approved call reads when, at the moment it would start, it is no
#: longer the call its standing decision approves, or no longer open.
NOT_OPEN = "Not run: this call is not the one that was approved, or it is no longer open."


def interrupted_with(reason: str | None) -> str:
    """What a call reads that a person refused after an earlier yes, when nothing
    says whether the call then started: that it may have run, and the reason."""
    return f"{INTERRUPTED}. {reason}" if reason and reason.strip() else INTERRUPTED


#: The key on the row the harness records just BEFORE it runs one approved
#: call: ``{"tool_call_id", "tool_name", "approval_id"}``.
STARTED_KEY = "harness_started"


def started_row(
    tool_call_id: str, tool_name: str, approval_id: str | None, position: int
) -> dict[str, Any]:
    """The write-ahead row for one call (``approval_id`` None for one nobody is
    asked about), keys in the shared order:
    an empty result row, then ``harness_started``, then ``harness_answers_step``
    (the 1-based position of the step) as the LAST key."""
    return {
        "type": "tool_result",
        "tool_results": [],
        "tool_approval_responses": [],
        STARTED_KEY: {
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "approval_id": approval_id,
        },
        ANSWERS_STEP: {"position": position},
    }


def started_calls(messages: Sequence[StoredRow]) -> set[tuple[int, str, str]]:
    """The calls the harness recorded as started, by (step position, call id,
    tool name): only a started row the harness itself recorded, whose mark
    names an earlier step with tool calls holding that call."""
    marks = _valid_marks(messages)
    started: set[tuple[int, str, str]] = set()
    for index, entry in enumerate(messages):
        mark = entry.message.get(STARTED_KEY)
        if index in marks and isinstance(mark, dict):
            started.add(
                (marks[index], _text(mark.get("tool_call_id")), _text(mark.get("tool_name")))
            )
    return started


def _too_late_to_stop(
    entries: Sequence[StoredRow],
    position: int,
    assistant: Mapping[str, Any],
    results: Mapping[int, Mapping[str, Any]],
    approval_id: str,
) -> bool:
    """Whether every call this approval could be about has started or has a
    result of its own, so a deny stops none of them.

    Calls that share an id all count: a started row names a call by its id and
    tool only, so it says so for several calls only when there is one for each.
    """
    marks = _valid_marks(entries)
    started: dict[tuple[str, str], set[str]] = {}
    for index, entry in enumerate(entries):
        mark = entry.message.get(STARTED_KEY)
        if marks.get(index) == position and isinstance(mark, dict):
            key = _text(mark.get("tool_call_id")), _text(mark.get("tool_name"))
            started.setdefault(key, set()).add(_text(mark.get("approval_id")))
    calls = list(enumerate(assistant["tool_calls"]))
    for request in assistant["tool_approval_requests"]:
        if request["approval_id"] != approval_id:
            continue
        meant = [(i, call["name"]) for i, call in calls if call["id"] == request["tool_call_id"]]
        if not meant or any(i in results and _says_no_result(results[i]) for i, _ in meant):
            return False
        for name, times in Counter(name for _, name in meant).items():
            waiting = any(i not in results for i, own in meant if own == name)
            if waiting and len(started.get((request["tool_call_id"], name), ())) < times:
                return False
    return True


def _open_started(entries: Sequence[StoredRow]) -> dict[int, dict[str, Any]]:
    """The started rows (by index) whose call has no result in its step, each
    with the answer the replay shows for it: ``INTERRUPTED``, for the call as
    its step stored it. Built for the request, never stored."""
    started = started_calls(entries)
    if not started:
        return {}
    steps, _ = _thread_steps(entries)
    paired = _paired(steps)
    open_calls: dict[tuple[int, str, str], dict[str, Any]] = {}
    for step, (position, assistant, _) in enumerate(steps):
        for index, call in enumerate(assistant["tool_calls"]):
            key = (position, call["id"], call["name"])
            if key in started and index not in paired[step] and key not in open_calls:
                open_calls[key] = tool_result_entry(
                    ToolCallInput(
                        id=call["id"],
                        name=call["name"],
                        arguments=call["arguments"],
                        result_id=call["result_id"],
                    ),
                    INTERRUPTED,
                )
    marks = _valid_marks(entries)
    answers: dict[int, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        mark = entry.message.get(STARTED_KEY)
        if index not in marks or not isinstance(mark, dict):
            continue
        key = (marks[index], _text(mark.get("tool_call_id")), _text(mark.get("tool_name")))
        if key in open_calls:
            answers[index] = open_calls.pop(key)
    return answers


def has_open_started(messages: Sequence[StoredRow]) -> bool:
    """Whether a call the harness recorded as started has no result yet: it
    may still be running."""
    return bool(_open_started(messages))


def own_approvals(messages: Sequence[StoredRow]) -> set[str]:
    """The approval ids the last step with tool calls asked for FIRST.

    An approval belongs to the step that first asked for it. A later row that
    repeats its approval id (a host's copy of the paused step, say) asks for
    nothing, so a decision for that approval never runs a call of the later
    row.
    """
    steps, _ = _thread_steps(messages)
    return own_approvals_of(messages, steps[-1][0]) if steps else set()


def step_position(messages: Sequence[StoredRow]) -> int:
    """The thread position of the last tool-calling step's assistant row."""
    steps, _ = _thread_steps(messages)
    return steps[-1][0] if steps else 0


def last_step_superseded(messages: Sequence[StoredRow]) -> bool:
    """Whether the last step with tool calls is superseded."""
    _, superseded = _thread_steps(messages)
    return bool(superseded) and superseded[-1]


def last_step_results(
    messages: Sequence[StoredRow],
) -> dict[int, dict[str, Any]]:
    """The results of the last tool-calling step, by call index."""
    steps, _ = _thread_steps(messages)
    return _paired(steps)[-1] if steps else {}


def _asked_in(row: Mapping[str, Any]) -> set[str]:
    """The approval ids this stored row asks under."""
    if row.get("type") == "assistant":
        return {_text(one.get("approval_id")) for one in _dicts(row.get("tool_approval_requests"))}
    if row.get("type") == "tool_approval_request":
        return {_text(one.get("id")) for one in _dicts(row.get("approvals"))}
    return set()


def _asked_later(entries: Sequence[StoredRow]) -> set[str]:
    """The approval ids first asked in a row of their own, about a step the harness recorded.

    The harness stores its questions in the step itself. So it asked nobody about such a
    call, and can have run it at once.
    """
    seen: set[str] = set()
    found: set[str] = set()
    by_harness = False
    for entry in entries:
        asked = _asked_in(entry.message) - seen
        if entry.message.get("type") == "assistant":
            by_harness = entry.harness
        elif by_harness:
            found |= asked
        seen |= asked
    return found


def _approvals_given(entries: Sequence[StoredRow]) -> tuple[set[str], set[str]]:
    """The approval ids ever approved with nothing to say whether the call
    then started, and the ones whose call is recorded just before it starts.

    A decision :func:`~prism_harness.record_approval` took is of the second
    kind, and so is any other for a step marked as recorded by the harness: the
    version that marked it recorded starts too. That is true only where no version
    older than the mark worked on the step: its approval looks the same, and it may
    have started the call without a record. An approval that the application
    recorded itself, for a step it recorded itself, does not run the call.

    The harness repeats a step's decisions beside its results, and that copy
    says nothing new. Nor does any other approval after a decision taken here,
    or one stored before the step that asks.

    One stored behind that step, but before the first row that asks under its id, is no
    answer either. Its call may have run by then, so it is of the first kind, whoever
    stored it.
    """
    askers = _asking_steps(entries)
    earlier: set[str] = set()
    current: set[str] = set()
    known: set[str] = set()
    asked: set[str] = set()
    passed: set[int] = set()
    for entry in entries:
        passed.add(entry.position)
        asked |= _asked_in(entry.message)
        if entry.harness and entry.message.get("tool_results") != []:
            continue
        normalised = _normalise(entry.message, [])
        if normalised is None or normalised["type"] != "tool_result":
            continue
        for decision in normalised["tool_approval_responses"]:
            approval = decision["approval_id"]
            step = askers.get(approval)
            if step is not None and step.position not in passed:
                continue
            early = decision["approved"] and step is not None and approval not in asked
            if entry.harness and not early:
                continue
            starts_recorded = not early and (
                entry.recorded_as == "decision" or (step is not None and step.harness)
            )
            if starts_recorded:
                known.add(approval)
            if decision["approved"] and (starts_recorded or approval not in known):
                (current if starts_recorded else earlier).add(approval)
    return earlier, current


def _asking_steps(entries: Sequence[StoredRow]) -> dict[str, StoredRow]:
    """The turn that first asked for each approval id: an approval is its own.

    Also a question that stands after a turn without a call, or before any turn:
    it is about no call of a later step, and an answer to it runs none.
    """
    askers: dict[str, StoredRow] = {}
    turn: StoredRow | None = None
    for entry in entries:
        kind = entry.message.get("type")
        if kind == "assistant":
            turn = entry
            asked, key = _dicts(entry.message.get("tool_approval_requests")), "approval_id"
        elif kind == "tool_approval_request":
            asked, key = _dicts(entry.message.get("approvals")), "id"
        else:
            continue
        for request in asked:
            askers.setdefault(_text(request.get(key)), turn or entry)
    return askers


def approved_before_starts(entries: Sequence[StoredRow]) -> set[str]:
    """The approval ids a version approved that may not have recorded starts."""
    return _approvals_given(entries)[0]


#: The stored rows that answer a step. Any other row after it means that the
#: conversation went on.
_ANSWERING = ("tool_result", "tool_approval_response", "tool_approval_request", COPIED_ROW)


def _went_on(entries: Sequence[StoredRow], position: int) -> bool:
    return any(
        entry.position > position and entry.message.get("type") not in _ANSWERING
        for entry in entries
    )


def _standing_decisions(entries: Sequence[StoredRow]) -> dict[str, dict[str, Any]]:
    """The decision that stands for each approval id."""
    standing: dict[str, dict[str, Any]] = {}
    for entry in entries:
        normalised = _normalise(entry.message, [])
        if normalised is not None and normalised["type"] == "tool_result":
            for decision in normalised["tool_approval_responses"]:
                key = decision["approval_id"]
                standing[key] = standing_decision(standing.get(key), decision)
    return standing


def decided_since(entries: Sequence[StoredRow], position: int) -> set[str]:
    """The approval ids a decision is stored for after the step at ``position``.
    One stored before the step is about an earlier question, never about its calls, also
    where the harness repeated a yes in a row it wrote for another step."""
    after = [entry for entry in entries if entry.position > position]
    own = [entry for entry in after if not _written_for_another(entry, position)]
    noes = {key for key, each in _standing_decisions(after).items() if not each["approved"]}
    return noes | set(_standing_decisions(own))


#: The rows that hold no result of a call.
_WITHOUT_RESULTS = (
    *SUPERSEDING,
    COPIED_ROW,
    "system",
    "tool_approval_request",
    "tool_approval_response",
    UNREADABLE_ENTRY,
)


def _unreadable_outcomes(entries: Sequence[StoredRow]) -> list[tuple[int, bool, object]]:
    """The starts the harness recorded, and the results, that nobody can read: each
    with the position of its step, whether it is a start, and what was stored."""
    found: list[tuple[int, bool, object]] = []
    behind: int | None = None
    marks: dict[int, int] | None = None
    for at, entry in enumerate(entries):
        row = entry.message
        kind = row.get("type")
        if kind == "assistant" and _dicts(row.get("tool_calls")):
            behind = entry.position
        if behind is None:
            continue
        if entry.harness and STARTED_KEY in row:
            marks = _valid_marks(entries) if marks is None else marks
            start = row[STARTED_KEY]
            if kind != "tool_result" or at not in marks or not isinstance(start, dict):
                found.append((marks.get(at, behind), True, start))
        if kind in _WITHOUT_RESULTS:
            continue
        listed = isinstance(row.get("tool_results"), list)
        alone = not listed and not isinstance(row.get("tool_approval_responses"), list)
        for one in _results_in(row):
            named = isinstance(one, dict) and not is_empty(_text(one.get("tool_call_id")))
            read = named and kind == "tool_result" and (alone if one is row else listed)
            # In a row of a type nobody knows, only a result that names a call is one.
            if not read and (named or kind == "tool_result"):
                found.append((behind, False, one))
    return found


def _results_in(row: Mapping[str, Any]) -> list[object]:
    """Every result a row holds, as it was stored: in its list, and the row itself in
    the form of 0.1.0. A null beside a list is none."""
    held = row.get("tool_results")
    found = held if isinstance(held, list) else [] if held in (None, "", {}) else [held]
    empty = "result" not in row or (isinstance(held, list) and row["result"] is None)
    return found if empty else [*found, row]


def _calls_they_mean(
    unreadable: Sequence[tuple[int, bool, object]],
    steps: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
) -> dict[tuple[int, int], bool]:
    """The calls, by step and call index, that such an entry could be about, and
    whether one of these is a start: the calls it names by an id, else every call of
    its step. None when it names calls that the step does not have."""
    meant: dict[tuple[int, int], bool] = {}
    places = {position: step for step, (position, _, _) in enumerate(steps)}
    for position, is_start, stored in unreadable if places else ():
        if (step := places.get(position)) is None:
            continue
        assistant = steps[step][1]
        calls = assistant["tool_calls"]
        said = stored if isinstance(stored, dict) else {}
        call_id, approval = _text(said.get("tool_call_id")), _text(said.get("approval_id"))
        asked = {
            question["tool_call_id"]
            for question in assistant["tool_approval_requests"]
            if question["approval_id"] == approval and not is_empty(approval)
        }
        ids = {call_id, _text(said.get("tool_call_result_id"))}
        ids = {each for each in ids if not is_empty(each)} | asked
        named = [i for i, call in enumerate(calls) if {call["id"], call["result_id"]} & ids]
        if not named:
            if not is_empty(call_id) and not (is_start and is_empty(approval)):
                continue
            tool = _text(said.get("tool_name", said.get("name")))
            if not is_start and any(
                is_empty(call["id"]) and (at == step or call["name"] == tool)
                for at, (_, earlier, _) in enumerate(steps[: step + 1])
                for call in earlier["tool_calls"]
                if said
            ):
                # A result without an id, where a call has none either.
                continue
        for index in named or range(len(calls)):
            meant[step, index] = is_start or meant.get((step, index), False)
    return meant


def calls_that_may_have_run(entries: Sequence[StoredRow]) -> dict[tuple[int, int], str]:
    """The calls, by step position and call index, whose approval an earlier
    version recorded with no record of the call's start, and that have no
    result and no started row, each with the text the model reads for it.

    Such a call is never run on that approval and gets no stored outcome. A new
    approval, given before anything else was sent, runs it. A denial closes it,
    and the model reads the person's reason after that text.

    So is a call whose start is stored in a form nobody can read, and one that a
    person was asked about and did not refuse, whose result is stored so. An
    earlier version can have stored that a later step replaced such a call: that is
    no result of it.

    So is a call that a person was asked about and did not refuse, beside a result with
    an id of it and of another call.

    So is one of a step the harness recorded that was asked about in a row of its own
    (:func:`_asked_later`), after a yes and while nobody answered. No approval runs it,
    and a denial is stored as for any other call.
    """
    earlier, current = _approvals_given(entries)
    unreadable = _unreadable_outcomes(entries)
    of_two = _of_two_calls(entries)
    added = _asked_later(entries)
    if not earlier and not unreadable and not of_two and not added:
        return {}
    steps, _ = _thread_steps(entries)
    paired = _paired(steps)
    started = started_calls(entries)
    standing = _standing_decisions(entries)
    askers = _asking_steps(entries)
    calls: dict[tuple[int, int], str] = {}

    def settled(step: int, index: int) -> bool:
        """The call has a result, or a start that can be read."""
        position, assistant, _ = steps[step]
        call = assistant["tool_calls"][index]
        result = paired[step].get(index)
        return (position, call["id"], call["name"]) in started or (
            result is not None and result["result"] != REPLACED_BY_LATER_STEP
        )

    asked: dict[tuple[int, int], dict[str, Any] | None] = {}
    for step, (position, assistant, _) in enumerate(steps):
        # An approval belongs to the step that first asked for it.
        own = {approval for approval, asker in askers.items() if asker.position == position}
        for request, index in paired_requests(assistant):
            approval = request["approval_id"]
            if index is None or approval not in own:
                continue
            given = standing.get(approval)
            asked[step, index] = given
            if approval in added and (given is None or given["approved"]):
                if not settled(step, index):
                    calls[(position, index)] = INTERRUPTED
                continue
            if approval not in earlier:
                continue
            if settled(step, index):
                continue
            decision = standing[approval]
            if not decision["approved"]:
                # A denial with a reason is recorded as the call's outcome
                # while the step still waits; later it is only shown.
                if not decision["reason"] or _went_on(entries, position):
                    calls[(position, index)] = interrupted_with(decision["reason"])
            elif approval not in current or _went_on(entries, position):
                calls[(position, index)] = INTERRUPTED
    for (step, index), is_start in _calls_they_mean(unreadable, steps).items():
        if settled(step, index):
            continue
        given = asked.get((step, index))
        refused = given is not None and not given["approved"]
        where = steps[step][0], index
        if is_start:
            calls[where] = interrupted_with(
                given["reason"] if given is not None and refused else None
            )
        elif (step, index) in asked and not refused:
            calls[where] = INTERRUPTED
    for step, index in _calls_they_mean(of_two, steps):
        given = asked.get((step, index))
        refused = given is not None and not given["approved"]
        if (step, index) in asked and not settled(step, index) and not refused:
            calls[steps[step][0], index] = MAY_BE_ANOTHERS
    return calls


def call_told(call: Mapping[str, Any]) -> tuple[str, str, str]:
    """A stored call as its id, tool and arguments name it."""
    return _text(call.get("id")), _text(call.get("name")), _canonical(call.get("arguments"))


def copies_of_waiting_calls(
    entries: Sequence[StoredRow],
) -> dict[tuple[int, tuple[str, str, str]], bool]:
    """The calls, by step position and :func:`call_told`, of steps the application
    recorded that repeat a call the harness knows never started: the last harness step
    holding it asked a person about it, and has neither a start nor a result of it.
    ``True`` for a call with the same id, tool and arguments, which did not run either;
    ``False`` for one with other arguments, which the application may have run. A call
    without an id names no earlier one."""
    steps, _ = _thread_steps(entries)
    paired = _paired(steps)
    started = started_calls(entries)
    closed = calls_that_may_have_run(entries)
    by_harness = {entry.position for entry in entries if entry.harness}
    own: dict[int, set[str]] = {}
    for approval_id, asker in _asking_steps(entries).items():
        own.setdefault(asker.position, set()).add(approval_id)
    waited: dict[tuple[str, ...], bool] = {}
    copies: dict[tuple[int, tuple[str, str, str]], bool] = {}
    for step, (position, assistant, _) in enumerate(steps):
        asked = asked_calls(assistant, paired[step])
        for index, call in enumerate(assistant["tool_calls"]):
            told = call_told(call)
            if is_empty(call["id"]):
                continue
            if position in by_harness:
                result = paired[step].get(index)
                waited[told] = waited[told[:2]] = (
                    asked.get(index) in own.get(position, set())
                    and (position, call["id"], call["name"]) not in started
                    and (position, index) not in closed
                    and (result is None or result["result"] == REPLACED_BY_LATER_STEP)
                )
            elif waited.get(told, waited.get(told[:2])):
                copies[position, told] = told in waited
    return copies


#: How the texts begin that the harness stores for a call that has no result of
#: its own.
_SAID_BY_THE_HARNESS = (
    "Not run: ",
    "Tool call was not run because ",
    "No approval response provided",
    INTERRUPTED,
    MAY_BE_ANOTHERS,
)


def _names_no_call(entries: Sequence[StoredRow], approval_id: str) -> bool:
    """Whether the question under this id names no call of the step that asked it."""
    asker = _asking_steps(entries).get(approval_id)
    return not any(
        request["tool_call_id"] == call["id"]
        for position, assistant, _ in _thread_steps(entries)[0]
        if asker is not None and position == asker.position
        for request in assistant["tool_approval_requests"]
        if request["approval_id"] == approval_id
        for call in assistant["tool_calls"]
    )


def _has_an_outcome(entries: Sequence[StoredRow], approval_id: str) -> bool:
    """Whether every call the approval was asked for has a stored result in its step."""
    asker = _asking_steps(entries).get(approval_id)
    steps, _ = _thread_steps(entries)
    answered: list[bool] = []
    for (position, assistant, _), paired in zip(steps, _paired(steps), strict=True):
        if asker is None or position != asker.position:
            continue
        questions = Counter(each["tool_call_id"] for each in assistant["tool_approval_requests"])
        for request, index in paired_requests(assistant):
            if request["approval_id"] != approval_id:
                continue
            call_id = request["tool_call_id"]
            same = [i for i, call in enumerate(assistant["tool_calls"]) if call["id"] == call_id]
            # With fewer questions than calls under the id, it can be about any of them.
            others = same if questions[call_id] < len(same) else []
            answered.append(index in paired and all(i in paired for i in others))
    return bool(answered) and all(answered)


def _has_started(entries: Sequence[StoredRow], approval_id: str) -> bool:
    """Whether every call the approval was asked for has a stored start in its step."""
    asker = _asking_steps(entries).get(approval_id)
    return any(
        asker is not None
        and position == asker.position
        and _too_late_to_stop(entries, position, assistant, {}, approval_id)
        for position, assistant, _ in _thread_steps(entries)[0]
    )


def refused_questions(entries: Sequence[StoredRow], approval_id: str) -> list[str]:
    """The approval ids a no is recorded under: each asked one that is the same but for
    the unseen characters at its ends, or the same number written in another form, unless
    the id as given was asked. Two whole numbers are compared as they stand. A yes counts
    for the exact id alone, so this is for a no only."""
    asked = _asking_steps(entries)
    if not isinstance(approval_id, str) or approval_id in asked or not _seen_part(approval_id):
        return [approval_id]
    alike = [each for each in asked if _may_be_one_id(each, approval_id)]
    return alike or [approval_id]


def takes_decision(entries: Sequence[StoredRow], approval_id: str, approved: bool) -> bool:
    """Whether a decision for ``approval_id`` is recorded; False when it would
    say nothing new.

    :raises HarnessError: ``approval_not_pending``, for a decision about a
        question the conversation does not hold, for an approve after a deny
        for the same approval, for a first one when its call already has a
        result, for one given again when the first one, recorded by an earlier
        version, may have run the call, and for a deny after an approve when
        every call it could be about has started or has a result. Where that
        approve does not count here, only when every such call has started. An
        approve of a question first asked in a row of its own, about a step the
        harness recorded, is refused too, since the call may have run.
    """
    if not isinstance(approval_id, str):
        # No question is asked under an id that is no text.
        raise HarnessError.approval_not_asked(approval_id)
    verdicts = decided([entry.message for entry in entries], approval_id)
    given = True in verdicts
    asked = _asking_steps(entries).get(approval_id)
    if asked is None and not approved and _seen_part(approval_id) == "":
        # It names no question, so it stops the step that waits now, also
        # when an earlier step had such a deny.
        return True
    if asked is not None:
        # An approve stored before the step that asks counts for nothing, also where the
        # harness repeated it in a row it wrote for another step.
        since = [
            entry.message
            for entry in entries[entries.index(asked) :]
            if not _written_for_another(entry, asked.position)
        ]
        verdicts -= {True} - decided(since, approval_id)
    if False in verdicts:
        if approved:
            raise HarnessError.approval_denied(approval_id)
        return False
    later = approved and approval_id in _asked_later(entries)
    if later and not _names_no_call(entries, approval_id):
        if _has_an_outcome(entries, approval_id):
            raise HarnessError.approval_answered(approval_id)
        # The harness asked nobody about that call, so it can have run at once.
        raise HarnessError.approval_given_before(approval_id)
    if True not in verdicts:
        if approval_id not in _asking_steps(entries):
            # Stored now, it would make the real answer to a later question
            # under this id look like one given twice.
            raise HarnessError.approval_not_asked(approval_id)
        if approved and _names_no_call(entries, approval_id):
            raise HarnessError.approval_without_call(approval_id)
        if approved and _has_an_outcome(entries, approval_id):
            # The step ended without this approval, and the person must not
            # think that it still runs the call.
            raise HarnessError.approval_answered(approval_id)
        if given and not approved and _has_started(entries, approval_id):
            # It has started already, so a deny stops nothing.
            raise HarnessError.approval_started(approval_id)
        return True
    earlier, current = _approvals_given(entries)
    asker = _asking_steps(entries).get(approval_id)
    if asker is None:
        return not approved
    if approved and (approval_id not in earlier or approval_id in current):
        return False
    steps, _ = _thread_steps(entries)
    at = next((i for i, (step, _, _) in enumerate(steps) if step == asker.position), None)
    if at is None:
        return not approved
    assistant = steps[at][1]
    index = next(
        i for request, i in paired_requests(assistant) if request["approval_id"] == approval_id
    )
    if index is None:
        return not approved
    results = _paired(steps)[at]
    if not approved:
        if _too_late_to_stop(entries, asker.position, assistant, results, approval_id):
            # A deny changes nothing any more, and the person must not think it did.
            raise HarnessError.approval_started(approval_id)
        return True
    result = results.get(index)
    call = assistant["tool_calls"][index]
    started = (asker.position, call["id"], call["name"]) in started_calls(entries)
    if result is not None and result["result"] != INTERRUPTED:
        return False
    if asker.recorded_as is None:
        raise HarnessError.approval_given_before(approval_id)
    return result is None and not started and not _went_on(entries, asker.position)


def open_calls(entries: Sequence[StoredRow], position: int) -> list[tuple[str, str, str | None]]:
    """The id, name and approval id of each call of the step at ``position`` that
    has no result and did not start, also once the conversation went on."""
    steps, _ = _thread_steps(entries)
    at = next(i for i, (step, _, _) in enumerate(steps) if step == position)
    assistant, paired = steps[at][1], _paired(steps)[at]
    own = own_approvals_of(entries, position)
    asked = {i: a for i, a in asked_calls(assistant, paired).items() if a in own}
    started = started_calls(entries)
    return [
        (call["id"], call["name"], asked.get(index))
        for index, call in enumerate(assistant["tool_calls"])
        if index not in paired and (position, call["id"], call["name"]) not in started
    ]


def approved_call_started(entries: Sequence[StoredRow], position: int) -> bool:
    """Whether a call of the step at ``position`` that asked a person has started and
    has no result: it may still be running."""
    steps, _ = _thread_steps(entries)
    at = next(i for i, (step, _, _) in enumerate(steps) if step == position)
    assistant, paired = steps[at][1], _paired(steps)[at]
    started = started_calls(entries)
    calls = assistant["tool_calls"]
    return any(
        index not in paired and (position, calls[index]["id"], calls[index]["name"]) in started
        for index in asked_calls(assistant, paired)
    )


def refusal_not_stored(
    entries: Sequence[StoredRow], position: int, refusal: Mapping[str, Any]
) -> bool:
    """Whether a call of the step at ``position`` that a person refused has no start,
    and this refusal is not stored for it yet. A result that the application
    recorded meanwhile does not take its place."""
    call = _text(refusal.get("tool_call_id")), _text(refusal.get("tool_name"))
    if (position, *call) in started_calls(entries):
        return False
    marks = _valid_marks(entries)
    return not any(
        (result.get("tool_call_id"), result.get("tool_name"), result.get("result"))
        == (*call, refusal["result"])
        for at, entry in enumerate(entries)
        if marks.get(at) == position
        for result in _dicts(entry.message.get("tool_results"))
    )


def own_approvals_of(entries: Sequence[StoredRow], position: int) -> set[str]:
    """The approval ids the step at ``position`` was the first to ask for."""
    return {a for a, step in _asking_steps(entries).items() if step.position == position}


def is_open(entries: Sequence[StoredRow], position: int, approval_id: str | None) -> bool:
    """Whether the call of the step at ``position`` this approval was asked
    for has no result and may not have run, read again right before it runs."""
    steps, _ = _thread_steps(entries)
    paired = _paired(steps)
    closed = calls_that_may_have_run(entries)
    return any(
        at == position
        and request["approval_id"] == approval_id
        and not (index in paired[step] or (index is not None and (at, index) in closed))
        for step, (at, assistant, _) in enumerate(steps)
        for request, index in paired_requests(assistant)
    )


def ran_without_asking(step: StoredRow, assistant: Mapping[str, Any]) -> bool:
    """Whether the harness itself ran this step, so a call of a tool taking no
    approval may have run: it recorded the step, or asked a person about
    others of its calls."""
    return step.harness or bool(assistant["tool_approval_requests"])


def lost_its_question(step: StoredRow, assistant: Mapping[str, Any]) -> bool:
    """Whether the harness asked a person about the only call of this step, and the
    question is gone: it stores the offered tools of a step only beside a question."""
    return (
        step.harness
        and "harness_tool_names" in step.message
        and len(assistant["tool_calls"]) == 1
        and not assistant["tool_approval_requests"]
    )


def replay_view(entries: Sequence[StoredRow]) -> list[dict[str, Any]]:
    """The thread as it is sent to the model: :func:`thread_view`, in which each
    call has one result, in the row right after its step, and an id no other
    call has. The result names the tool its call names, whatever was stored with it. A
    call whose result is not known reads that it may have run. A call whose
    arguments cannot be used is sent as :func:`as_stored_call` says, never with an empty
    set nobody gave. Nothing of it is stored."""
    view = thread_view([entry.message for entry in entries], entries)
    steps, _ = _thread_steps(entries)
    read, refused = _results_read(entries, steps)
    closed = calls_that_may_have_run(entries)
    known = {
        value
        for _, assistant, _ in steps
        for call in assistant["tool_calls"]
        for value in (call["id"], call["result_id"])
        if value is not None and not is_empty(value)
    }
    sent: list[dict[str, Any]] = []
    placed: list[int] = []
    for at, row in enumerate(view):
        if row["type"] == "tool_result":
            # Only a result that names no call of the thread stays where it is.
            row["tool_results"] = [
                entry
                for entry in row["tool_results"]
                if _names_a_call(entry)
                and entry["tool_call_id"] not in known
                and entry["tool_call_result_id"] not in known
            ]
            if (
                (placed and placed[-1] == len(sent) - 1)
                or row["tool_results"]
                or row["tool_approval_responses"]
            ):
                sent.append(row)
            continue
        sent.append(row)
        if row["type"] == "assistant" and row["tool_calls"]:
            placed.append(len(sent) - 1)
            if at + 1 == len(view) or view[at + 1]["type"] != "tool_result":
                sent.append(tool_result_row([]))
    _give_ids(sent, placed, [position for position, _, _ in steps])
    _distinct_ids(sent, placed, [position for position, _, _ in steps])
    under_new = _distinct_result_ids(sent, placed, [position for position, _, _ in steps])
    for step, at in enumerate(placed):
        position, stored, _ = steps[step]
        answered: list[tuple[tuple[int, int], dict[str, Any]]] = []
        for index, call in enumerate(sent[at]["tool_calls"]):
            order, entry = read.get((step, index), (_LAST, None))
            doubt = closed.get((position, index))
            if entry is not None and doubt and entry["result"] == REPLACED_BY_LATER_STEP:
                # An earlier version stored it for a call that may have run.
                entry = {**entry, "result": doubt}
            if entry is None:
                entry = tool_result_entry(
                    ToolCallInput(
                        id=call["id"],
                        name=call["name"],
                        arguments=call["arguments"],
                        result_id=call["result_id"],
                    ),
                    closed.get((position, index), refused.get((step, index), INTERRUPTED)),
                )
            result_id = entry["tool_call_result_id"]
            if (
                call["id"] != stored["tool_calls"][index]["id"]
                or (step, index) in under_new
                or not _names_a_call(entry)
            ):
                result_id = call["result_id"]
            elif result_id is not None and is_empty(result_id):
                result_id = call["id"]
            named = {"tool_call_id": call["id"], "tool_name": call["name"]}
            answered.append((order, {**entry, **named, "tool_call_result_id": result_id}))
        # In the order the results were stored, those of no stored result last. A step
        # whose calls share an id, or where one has none, keeps the order of its calls.
        ids = [call["id"] for call in stored["tool_calls"]]
        if len(set(ids)) == len(ids) and not any(is_empty(one) for one in ids):
            answered.sort(key=lambda one: one[0])
        after = sent[at + 1]
        after["tool_results"] = [*(entry for _, entry in answered), *after["tool_results"]]
    # Last, so that every pairing above reads such arguments as none.
    as_given = [
        given
        for entry in entries
        if entry.message.get("type") == "assistant"
        and (given := _dicts(entry.message.get("tool_calls")))
    ]
    for given, at in zip(as_given, placed, strict=True):
        sent[at]["tool_calls"] = [
            as_stored_call(call) if _cannot_be_used(own) else call
            for call, own in zip(sent[at]["tool_calls"], given, strict=True)
        ]
    reasons = [no["reason"] or "" for no in _standing_decisions(entries).values()]
    broken = [reason for reason in reasons if _has_lone_surrogate(reason)]
    for row in (each for each in sent if each.get("type") == "tool_result"):
        for entry in row["tool_results"]:
            # A person's reason is not the result of a tool that ran, and the text for
            # a call that did not run can quote the name the model gave.
            said = entry["result"].replace(entry["tool_name"], "")
            if _has_lone_surrogate(said) and not any(one in entry["result"] for one in broken):
                entry["result"] = UNWRITABLE_STORED_RESULT
    return sent


#: A row of the thread and a place in it.
_Place = tuple[int, int]

#: The place of a result that is not stored: after every stored one.
_LAST = (sys.maxsize, 0)


def _names_a_call(entry: Mapping[str, Any]) -> bool:
    """Whether a stored result has a call id or a result id."""
    return not is_empty(entry["tool_call_id"]) or not is_empty(entry["tool_call_result_id"] or "")


def _has_an_id(entry: Mapping[str, Any]) -> bool:
    """Whether a stored result can be compared with the calls by an id: a call
    and a result are matched exactly, and only a missing id is an empty one."""
    return bool(entry["tool_call_id"] or entry["tool_call_result_id"])


@dataclass(frozen=True)
class _Call:
    """One call of the thread: its number in the thread, its step (counted
    from 0) and its place in it."""

    number: int
    step: int
    index: int
    id: str
    result_id: str
    name: str
    arguments: Mapping[str, Any]
    exact: str

    def named_as(self, name: str) -> bool:
        return name in ("", self.name)


@dataclass(frozen=True)
class _Recorded:
    """One result the application recorded: its row and place in it, how many
    calls the thread held before it, and the step before it, with whether no
    message stands between them. And whether it names its call by the second id alone."""

    order: tuple[int, int]
    calls: int
    step: int
    beside: bool
    entry: dict[str, Any]
    by_second_id: bool


@dataclass(frozen=True)
class _No:
    """A person's no to a call: what it says and the row it was first recorded
    in; whether the call may have run on an earlier yes with no record of its
    start; and whether the no can be about this call alone."""

    text: str
    at: int
    unclear: bool
    certain: bool


def _results_read(
    entries: Sequence[StoredRow],
    steps: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
) -> tuple[
    dict[tuple[int, int], tuple[tuple[int, int], dict[str, Any] | None]],
    dict[tuple[int, int], str],
]:
    """The one result the model reads for each call, by step and call index,
    with its place among the stored results. A call without one there has no
    result that is certainly its own. Beside it, what a person's no says of the
    calls that read it in the place of a result.

    This decides only what is READ. What has an outcome, and so what may run,
    is :func:`_paired`'s to say.

    A row the harness recorded answers the step it names, and nothing else. A
    result the application recorded belongs to a call before it, named by the call's
    own id, or by its second id where no call before it has the id as its own:

    - the only one with its id;
    - else one with its id (when it has one), its tool and exactly its
      arguments. Where calls of several steps have them, one of the last step
      before it, and none when that step has no such call. Of equal calls of
      one step the first still open; when none is open, the latest result is
      the one read. Whole numbers written as ``1`` and ``1.0`` are the same
      when one call alone fits;
    - else, handed out once all of those are, only when the calls it can mean
      are ONE call, answered or not. A call the harness had said did not
      run, or a person had refused, before the result was recorded, is not one
      of them. The step right before it decides, while every earlier call it
      can mean has a result of its own. It is never a call of an earlier step
      while another step has a call with the same id and tool.

    Any other result is read for no call: it stays stored.

    Of several results of one call, the latest with the call's own arguments is
    read, whatever was recorded after it: the application's before the
    harness's. When none has them and they are not the same, none is read, and
    the call may have run. One that names the call by its second id alone does not
    replace one under the call's own id that is read already.

    What the tool gave stays when a later step stood behind it before the application
    recorded a result, and beside each result that does not name the call by its own id.
    Otherwise the application's is read in its place, also one with other arguments when
    no second one differs from it.

    A call a person refused keeps the no. Three results of the application's
    are read for it all the same:

    - one with the call's id, recorded before the no;
    - one with an id only this call had, recorded after the no, when the call had
      started, or may have run on a yes with no record of its start;
    - one without an id, recorded before the no, when its tool and arguments are
      exactly this call's and no other call's, and it is no text of the
      harness's own.

    Once the thread held a later call that the result can mean as well, a refused
    call with no recorded start reads none that is recorded from then on.
    """
    calls: list[_Call] = []
    first_of: list[int] = []
    for step, (_, assistant, _) in enumerate(steps):
        first_of.append(len(calls))
        for index, call in enumerate(assistant["tool_calls"]):
            result_id = call["result_id"] or ""
            calls.append(
                _Call(
                    number=len(calls),
                    step=step,
                    index=index,
                    id=call["id"],
                    result_id=result_id,
                    name=call["name"],
                    arguments=call["arguments"],
                    exact=_canonical(call["arguments"]),
                )
            )
    first_of.append(len(calls))
    recorded, own, order, since, began = _stored_results(entries, steps, first_of)
    refused = _refused(entries, steps, first_of)

    read: dict[int, dict[str, Any]] = {}
    sure: set[int] = set()
    kept_refused: set[int] = set()

    def is_refused(call: _Call) -> bool:
        """A person refused the call, and it has no output of the tool."""
        text = own.get(call.number, {}).get("result")
        return call.number in refused and (
            text is None
            or text == refused[call.number].text
            or text.startswith(_SAID_BY_THE_HARNESS)
        )

    def may_have_run(number: int) -> bool:
        """The refused call was started, or nothing says that it was not."""
        text = own.get(number, {}).get("result")
        return number in began or text == INTERRUPTED or refused[number].unclear

    def refused_before(call: _Call, result: _Recorded) -> bool:
        """A person had refused the call when the result was recorded, and it
        certainly did not run."""
        return (
            is_refused(call)
            and refused[call.number].at < result.order[0]
            and not may_have_run(call.number)
        )

    #: For each result asked about, the last step with a call that it can mean.
    last_step: dict[tuple[int, int], int] = {}

    def passed_over(call: _Call, result: _Recorded, named: Sequence[_Call]) -> bool:
        """A person refused the call, no start of it is recorded, and the thread
        held a later call the result can mean. Its arguments do not make it the
        refused one's, whether it was recorded before the no or after it."""
        if result.order not in last_step:
            # The calls stand in the order of their steps: the last that fits decides.
            last_step[result.order] = next(
                (
                    other.step
                    for other in reversed(named or by_id.get("", []))
                    if other.number < result.calls and other.named_as(result.entry["tool_name"])
                ),
                -1,
            )
        return (
            is_refused(call)
            and call.number not in began
            and call.number not in read
            and last_step[result.order] > call.step
        )

    def stays_refused(call: _Call, result: _Recorded, only_one: bool = False) -> bool:
        """The person's no is what the call reads, not this result. ``only_one``:
        the result has an id that no other call had when it was recorded."""
        if not is_refused(call):
            return False
        no, entry = refused[call.number], result.entry
        if _has_an_id(entry):
            # It started, or an earlier version said nothing of its start.
            ran = call.number in began or no.unclear
            return result.order[0] > no.at and not (only_one and ran)
        if call.id == "" and (call.number in began or no.unclear):
            # The same for a call that has no id a result could name.
            return False
        exact = _canonical(entry["args"])
        return not (
            result.order[0] < no.at
            and entry["tool_name"] == call.name
            and exact == call.exact
            and sum(other.name == call.name and other.exact == exact for other in calls) == 1
            and entry["result"] != DENIED
            and not entry["result"].startswith(_SAID_BY_THE_HARNESS)
        )

    def is_open(call: _Call) -> bool:
        """No result of the application's, and no outcome of the harness's."""
        text = own.get(call.number, {}).get("result")
        return call.number not in read and (text is None or text.startswith(_SAID_BY_THE_HARNESS))

    def has_output(call: _Call) -> bool:
        """The harness stored what the tool gave for the call."""
        text = own.get(call.number, {}).get("result")
        return (
            text is not None and not text.startswith(_SAID_BY_THE_HARNESS) and not is_refused(call)
        )

    def how_well(call: _Call, entry: Mapping[str, Any]) -> int:
        """4: a result with exactly the call's arguments; 3: with only whole
        numbers written otherwise; 2: with other arguments; 1: under another
        tool's name; 0: a text of the harness's own, which is no result."""
        if entry["result"] == DENIED or entry["result"].startswith(_SAID_BY_THE_HARNESS):
            return 0
        if not call.named_as(entry["tool_name"]):
            return 1
        if _canonical(entry["args"]) == call.exact:
            return 4
        return 3 if _same_numbers(call.arguments, entry["args"]) else 2

    #: For each call, how well the results given to it fit, and what they say.
    given: dict[int, tuple[int, frozenset[str]]] = {}
    #: The calls that read a result under their own id.
    under_own_id: set[int] = set()

    def give(call: _Call, result: _Recorded, only_one: bool = False) -> bool:
        """Whether the call reads this result now."""
        if stays_refused(call, result, only_one):
            kept_refused.add(call.number)
            return False
        entry = result.entry
        fits = how_well(call, entry)
        output = has_output(call)
        if output and (
            call.step < result.step or result.by_second_id or entry["tool_call_id"] != call.id
        ):
            # The conversation went on with what the tool gave, or the result does not
            # name the call by its own id.
            return False
        second = result.by_second_id or entry["tool_call_id"] not in ("", call.id)
        if second and call.number in under_own_id:
            return False
        # Else the application's result takes its place, unless the tool's name
        # is all that says it is this call's.
        best, told = given.get(call.number, (2 if output else 0, frozenset()))
        if fits < best:
            return False
        said = _canonical([entry["tool_name"], entry["args"], entry["result"]])
        told = (told if fits == best else frozenset()) | {said}
        given[call.number] = (fits, told)
        if fits in (1, 2) and len(told) > 1:
            if output:
                # None of them takes the place of what the tool gave either.
                read.pop(call.number, None)
                return False
            # Several results, and none with the call's arguments: none is read.
            entry = {**entry, "result": INTERRUPTED, "artifacts": []}
        read[call.number] = entry
        order[call.number] = min(order.get(call.number, result.order), result.order)
        if not result.by_second_id and entry["tool_call_id"] == call.id:
            under_own_id.add(call.number)
        return True

    def one_of(equal: Sequence[_Call], result: _Recorded) -> _Call:
        """One of several equal calls: one of the last step before the result
        that has nothing yet, else the first still open, else the last."""
        still = [call for call in equal if is_open(call)]
        if still:
            return min(still, key=lambda c: (c.step != result.step, c.number in own, c.number))
        return ([call for call in equal if call.step == result.step] or list(equal))[-1]

    # BEGIN may-have-run: together with what `began` and `stray` are for, all
    # that has to go to take this wording out again.
    doubted: set[int] = set()

    def doubt(result: _Recorded, named: Sequence[_Call], meant: Sequence[_Call]) -> None:
        """A result is read for no call: each call with its id that it could
        have been meant for may have run. One without an id says that only of
        calls without one."""
        under_id = named or [
            call
            for call in calls[: result.calls]
            if call.id == "" and call.named_as(result.entry["tool_name"])
        ]
        could = [call for call in under_id if call in meant]
        if could or named or not meant:
            doubted.update(call.number for call in could or under_id)

    #: The results without an id that are read for no call, each with the calls it fits.
    stray: list[tuple[_Recorded, list[_Call]]] = []
    # END may-have-run

    given_in: dict[int, int] = {}
    by_id: dict[str, list[_Call]] = {}
    by_result_id: dict[str, list[_Call]] = {}
    by_name: dict[str, list[_Call]] = {}
    for call in calls:
        by_id.setdefault(call.id, []).append(call)
        by_result_id.setdefault(call.result_id, []).append(call)
        by_name.setdefault(call.name, []).append(call)

    left: list[tuple[_Recorded, list[_Call], list[_Call]]] = []
    for result in recorded:
        entry = result.entry
        name, arguments = entry["tool_name"], entry["args"]
        result_id = entry["tool_call_result_id"] or ""
        has_id = _has_an_id(entry)
        named: list[_Call] = []
        if has_id:
            if entry["tool_call_id"] == "":
                named = by_result_id.get(result_id, [])
            else:
                named = by_id.get(entry["tool_call_id"], [])
                if not any(call.number < result.calls for call in named):
                    # No call before it has the id as its own: it is a second id.
                    named = by_result_id.get(entry["tool_call_id"], [])
                if result_id != "":
                    named = [call for call in named if call.result_id == result_id] or named
            named = [call for call in named if call.number < result.calls]
            if not named:
                continue
            if len(named) == 1:
                if give(named[0], result, only_one=True):
                    sure.add(named[0].number)
                continue
            fits = [call for call in named if call.named_as(name)]
        else:
            fits = [call for call in by_name.get(name, []) if call.number < result.calls]
        if not arguments:
            left.append((result, fits, named))
            continue
        exact = _canonical(arguments)
        same = [call for call in fits if call.exact == exact]
        if not has_id:
            same = [call for call in same if call.id == ""] or same
        near = same or [call for call in fits if _same_numbers(call.arguments, arguments)]
        if near and all(passed_over(call, result, named) for call in reversed(near)):
            # The call it fits was refused: it is another's, or read for none.
            left.append((result, fits, named))
            continue
        if same:
            # The same result recorded once more says nothing new.
            if len(same) > 1 and any(
                read.get(call.number) == entry and given_in[call.number] < result.order[0]
                for call in same
                if call.number in given_in
            ):
                continue
            turned_down = {
                c.number for c in same if stays_refused(c, result) or passed_over(c, result, named)
            }
            if same[0].step != same[-1].step:
                # Calls of several steps fit: it is one of the step right before it, or none.
                beside = [c for c in same if c.step == result.step]
                if not beside:
                    if has_id:
                        doubt(result, named, same)
                    else:
                        stray.append((result, same))
                    continue
                same = beside
            # Of equal calls, one that no person refused.
            call = one_of([c for c in same if c.number not in turned_down] or same, result)
            if turned_down and has_output(call):
                # It comes to this call only because another was refused, and never
                # takes the place of what a tool gave.
                continue
            if give(call, result):
                given_in[call.number] = result.order[0]
                sure.add(call.number)
            continue
        if len(near) == 1:
            if give(near[0], result):
                sure.add(near[0].number)
            continue
        if near and has_id:
            doubt(result, named, near)
            continue
        if near:
            stray.append((result, near))
            continue
        if has_id:
            left.append((result, fits, named))
            continue
        # Other arguments than any call's: only a thread with one call of the
        # tool can tell whose they are.
        fits = [call for call in calls[: result.calls] if call.named_as(name)]
        if len(fits) == 1 and fits[0].number not in sure:
            give(fits[0], result)
        else:
            stray.append((result, fits))

    unrun = _never_ran(entries, steps, own, first_of, refused)

    def can_mean(result: _Recorded, call: _Call) -> bool:
        """The call has a result, or was not said to have not run before this one."""
        return call.number in read or (
            (call.number not in unrun or since[call.number] > result.order)
            and not refused_before(call, result)
        )

    for result, fits, named in left:
        name, arguments = result.entry["tool_name"], result.entry["args"]
        if not _has_an_id(result.entry):
            fits = [call for call in calls[: result.calls] if call.named_as(name)]
        else:
            # A call stored without an id can be the one it means too.
            fits = fits + [
                call
                for call in by_id.get("", [])
                if call.number < result.calls and call.named_as(name) and call not in fits
            ]
        over = {call.number for call in fits if passed_over(call, result, named)}
        kept_refused.update(call.number for call in fits if refused_before(call, result))
        kept_refused.update(over)
        fits = [call for call in fits if can_mean(result, call) and call.number not in over]
        here = [call for call in fits if result.beside and call.step == result.step]
        earlier = [call for call in fits if call.step != result.step]
        pool = here if here and not any(is_open(call) for call in earlier) else fits
        if not pool or (len(pool) > 1 and (arguments or not _equal_without_arguments(pool))):
            doubt(result, named, fits)
            continue
        # Up to 0.5.3 the harness wrote a step's results once more when it
        # finished the step, in a row of its run that does not say so.
        if (
            len(pool) > 1
            and entries[result.order[0]].run_id is not None
            and any(
                read.get(call.number) == result.entry
                and given_in.get(call.number, result.order[0]) < result.order[0]
                for call in pool
            )
        ):
            doubt(result, named, pool)
            continue
        call = pool[0] if len(pool) == 1 else one_of(pool, result)
        # Not one of an earlier step while another step has the id and tool too: only
        # its arguments could tell that it is that call's.
        if (
            call.step != result.step
            and (_has_an_id(result.entry) or call.id == "")
            and any(
                other.step != call.step and other.number < result.calls and other.named_as(name)
                for other in named or by_id.get("", [])
            )
        ):
            doubt(result, named, fits)
            continue
        # Never in the place of a result that names its call exactly, unless
        # there is no other call it can mean.
        if call.number in sure and (arguments or len(fits) > 1):
            doubt(result, named, fits)
            continue
        if over and has_output(call):
            continue
        if give(call, result):
            given_in[call.number] = result.order[0]

    #: What each refused call reads that may have run.
    in_doubt = {
        number: INTERRUPTED if number in began or no.text == DENIED else interrupted_with(no.text)
        for number, no in refused.items()
        if no.unclear or (no.text == DENIED and may_have_run(number))
    }
    for number, said in in_doubt.items():
        # What was stored for it can be the no alone, also in a row that does not
        # say the harness recorded it, or only that it may have run.
        for texts in (read, own):
            if texts.get(number, {}).get("result") in (refused[number].text, INTERRUPTED):
                texts[number] = {**texts[number], "result": said}
    for number, no in refused.items():
        # Whatever the harness stored for why it did not run, a person refused it.
        stored = str(own.get(number, {}).get("result", ""))
        not_run = no.certain and not no.unclear and number not in began
        ours = stored.startswith(_SAID_BY_THE_HARNESS) and not stored.startswith(
            (INTERRUPTED, MAY_BE_ANOTHERS)
        )
        if not_run and ours:
            own[number] = {**own[number], "result": no.text}

    # A result the harness counts for a refused call, so that it stored no
    # outcome, and that is read for none.
    paired = _paired(steps)
    kept_refused.update(
        number
        for number in refused
        if number not in own and calls[number].index in paired[calls[number].step]
    )

    # BEGIN may-have-run
    for result, fits in stray:
        doubt(result, [], [call for call in fits if can_mean(result, call)])
    for number in doubted:
        if (
            number not in began
            and number not in refused
            and own.get(number, {}).get("result") in _WAS_NOT_RUN
        ):
            own[number] = {**own[number], "result": INTERRUPTED}
    # END may-have-run

    # Beside a result with an id of two calls, one without an outcome of its own.
    of_two = {
        number
        for step, index in _calls_they_mean(_of_two_calls(entries), steps)
        if (number := first_of[step] + index) not in refused and number not in read
    }
    for number in of_two & own.keys():
        if own[number]["result"] in (*_WAS_NOT_RUN, INTERRUPTED):
            own[number] = {**own[number], "result": MAY_BE_ANOTHERS}
    in_place = {(calls[n].step, calls[n].index): MAY_BE_ANOTHERS for n in of_two}

    return (
        {
            (call.step, call.index): (
                order[call.number],
                read.get(call.number) or own.get(call.number),
            )
            for call in calls
            if call.number in order
        },
        {
            # Never only that a person refused it where it may have run.
            (calls[n].step, calls[n].index): in_doubt.get(
                n, INTERRUPTED if n in began else refused[n].text
            )
            for n in kept_refused
        }
        | in_place,
    )


def _equal_without_arguments(calls: Sequence[_Call]) -> bool:
    """Whether these are calls of one step and one tool that take no arguments."""
    return len({(call.step, call.name) for call in calls}) == 1 and not any(
        call.arguments for call in calls
    )


def _stored_results(
    entries: Sequence[StoredRow],
    steps: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    first_of: Sequence[int],
) -> tuple[
    list[_Recorded],
    dict[int, dict[str, Any]],
    dict[int, tuple[int, int]],
    dict[int, tuple[int, int]],
    set[int],
]:
    """The results the application recorded, the result the harness recorded
    for each call (by the call's number), the place of each of those, the place
    since which the harness says what it says of a call, and the calls it recorded
    as started: what it stored for one of those is what the tool gave.

    A row the harness recorded repeats the application's results beside its
    own; what it repeats is not an answer of the harness's. But an entry equal to a
    result under the second id alone is what the tool gave, when the run that ran the
    call stored it and nothing that the tool gave is stored before it.
    """
    ordinals = {position: step for step, (position, _, _) in enumerate(steps)}
    marks = _valid_marks(entries)
    recorded: list[_Recorded] = []
    said: dict[int, dict[tuple[str, str, str, int], tuple[_Place, _Place, dict[str, Any]]]] = {}
    repeated: dict[int, dict[str, int]] = {}
    order: dict[int, tuple[int, int]] = {}
    began: set[int] = set()
    #: The run of each step, and of each call whose start is recorded.
    ran_in: set[tuple[object, ...]] = set()
    step, beside = -1, False
    for at, stored in enumerate(entries):
        if stored.position in ordinals:
            step, beside = ordinals[stored.position], True
            ran_in.add((step, stored.run_id))
            continue
        if stored.message.get("type") in SUPERSEDING:
            beside = False
        row = _normalise(stored.message, [])
        if row is None or row.get("type") != "tool_result" or step == -1:
            continue
        results = _parsed_arguments(stored.message, row["tool_results"])
        if not stored.harness:
            beside_it = repeated.setdefault(step, {})
            raw = _dicts(stored.message.get("tool_results")) or [stored.message]
            for place, entry in enumerate(results):
                beside_it[_canonical(entry)] = beside_it.get(_canonical(entry), 0) + 1
                alone = not entry["tool_call_id"] and bool(entry["tool_call_result_id"])
                by_second = alone or _BY_SECOND_ID in raw[place]
                one = _Recorded((at, place), first_of[step + 1], step, beside, entry, by_second)
                recorded.append(one)
            continue
        of = ordinals[marks[at]] if at in marks else step
        mark = stored.message.get(STARTED_KEY)
        if at in marks and isinstance(mark, dict):
            # The call that started is shown in this place until it has a result.
            started = (_text(mark.get("tool_call_id")), _text(mark.get("tool_name")))
            ran_in.add((of, *started, stored.run_id))
            for index, call in enumerate(steps[of][1]["tool_calls"]):
                number = first_of[of] + index
                if (call["id"], call["name"]) == started and number not in order:
                    order[number] = (at, 0)
                    began.add(number)
                    break
        left_over = dict(repeated.get(of, {}))
        used: set[tuple[str, str, str, int]] = set()
        for place, entry in enumerate(results):
            same = (entry["tool_call_id"], entry["tool_name"], _canonical(entry["args"]))
            # A result keeps the number it was first stored under: a later row can hold
            # those with the same id, tool and arguments in another order.
            unused = (*same, 1)
            while unused in used:
                unused = (*same, unused[3] + 1)
            nth, before = unused, said.get(of, {})
            while nth in before and (nth in used or before[nth][2] != entry):
                nth = (*same, nth[3] + 1)
            if nth not in before:
                nth = unused
            if left_over.get(_canonical(entry), 0) > 0:
                left_over[_canonical(entry)] -= 1
                # A later run only copies it. The run of the call gives the tool's own words,
                # also where the application stored the same ones meanwhile.
                stands = before.get(nth)
                if not (
                    ran_in & {(of, stored.run_id), (of, *same[:2], stored.run_id)}
                    and (not stands or _says_no_result(stands[2]))
                    and any(r.by_second_id and (r.step, r.entry) == (of, entry) for r in recorded)
                ):
                    continue
            used.add(nth)
            answers = said.setdefault(of, {})
            now = (at, place)
            first, since_then, earlier = answers.get(nth, (now, now, entry))
            # A later row says the same call's outcome anew, but a text for a
            # call that has none never takes the place of a tool's output.
            if entry["result"].startswith(_SAID_BY_THE_HARNESS) and not earlier[
                "result"
            ].startswith(_SAID_BY_THE_HARNESS):
                entry = earlier
            elif entry["result"] != earlier["result"]:
                since_then = now
            answers[nth] = (first, since_then, entry)
    reasons = {no["reason"] for no in _standing_decisions(entries).values() if no["reason"]}
    # The same reason, stored for a call that may have run.
    reasons |= {interrupted_with(reason) for reason in reasons if reason.strip()}
    own: dict[int, dict[str, Any]] = {}
    since: dict[int, _Place] = {}
    for of, answers in said.items():
        position, assistant, _ = steps[of]
        placed = [{**entry, _PLACE: (first, then)} for first, then, entry in answers.values()]
        by_order = _told_by_order(assistant["tool_calls"], placed)
        for index, entry in _paired([(position, assistant, placed)], by_order)[0].items():
            number = first_of[of] + index
            first, since[number] = entry.pop(_PLACE)
            order[number] = min(order.get(number, first), first)
            own[number] = entry
        # Of equal calls, the first are the ones that have a result: what the
        # harness says of one without a result it says of the last of them.
        equal: dict[tuple[str, str, str], list[int]] = {}
        for index, call in enumerate(assistant["tool_calls"]):
            key = (call["id"], call["name"], _canonical(call["arguments"]))
            equal.setdefault(key, []).append(first_of[of] + index)
        for numbers in equal.values():
            # A person's own reason stays with the call that was refused.
            told = [
                n
                for n in numbers
                if n in own
                and n not in began
                and _says_no_result(own[n])
                and own[n]["result"] not in reasons
            ]
            free = [n for n in numbers if n in told or (n not in own and n not in began)]
            texts = [(own.pop(n), since.pop(n), order.pop(n)) for n in told]
            for number, text in zip(free[len(free) - len(told) :], texts, strict=True):
                own[number], since[number], order[number] = text
    return recorded, own, order, since, began


def _says_no_result(entry: Mapping[str, Any]) -> bool:
    """Whether this is what the harness stores for a call without a result."""
    return str(entry["result"]).startswith(_SAID_BY_THE_HARNESS)


def _refused(
    entries: Sequence[StoredRow],
    steps: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    first_of: Sequence[int],
) -> dict[int, _No]:
    """The calls, by number, that a person refused, each with that no. An
    approval belongs to the step that first asked for it, and where calls share
    an id, to one that did not run."""
    standing = _standing_decisions(entries)
    asked = _asking_steps(entries)
    said_no: dict[str, int] = {}
    said_yes: set[str] = set()
    passed: set[int] = set()
    for at, stored in enumerate(entries):
        passed.add(stored.position)
        row = _normalise(stored.message, [])
        if row is not None and row["type"] == "tool_result":
            for decision in row["tool_approval_responses"]:
                if not decision["approved"]:
                    said_no.setdefault(decision["approval_id"], at)
                elif (own := decision["approval_id"]) not in said_no and (
                    own not in asked or asked[own].position in passed
                ):
                    said_yes.add(own)
    refused: dict[int, _No] = {}
    if not said_no:
        return refused
    unclear = said_yes & approved_before_starts(entries)
    meant = _calls_they_mean(_unreadable_outcomes(entries), steps)
    began = {call for call, is_start in meant.items() if is_start}
    paired = _paired(steps)
    for step, (position, assistant, _) in enumerate(steps):
        no = {
            approval: standing[approval]["reason"] or DENIED
            for request in assistant["tool_approval_requests"]
            if (approval := request["approval_id"]) in said_no
            and asked[approval].position == position
        }
        if not no:
            continue
        calls = assistant["tool_calls"]
        ran = {
            index
            for index, entry in paired[step].items()
            if entry["result"] not in no.values()
            and not entry["result"].startswith(_SAID_BY_THE_HARNESS)
        }
        approval_of = asked_calls(assistant, ran)
        told = {calls[index]["id"] for index in approval_of}
        for request, index in paired_requests(assistant):
            if index is not None and calls[index]["id"] not in told:
                approval_of[index] = request["approval_id"]
        ids, several = Counter(call["id"] for call in calls), _unclear_questions(assistant)
        for index, approval in approval_of.items():
            if approval in no:
                call_id = calls[index]["id"]
                refused[first_of[step] + index] = _No(
                    text=no[approval],
                    at=said_no[approval],
                    unclear=approval in unclear or (step, index) in began,
                    certain=ids[call_id] == 1 and call_id not in several,
                )
    return refused


def _never_ran(
    entries: Sequence[StoredRow],
    steps: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    own: Mapping[int, Mapping[str, Any]],
    first_of: Sequence[int],
    refused: Mapping[int, _No],
) -> set[int]:
    """The calls, by number, that certainly did not run: a person refused the
    call and had not said yes to a version that recorded no starts, or the
    harness did not run a call of a step it recorded itself. Of a step the
    application recorded, the application may have run it."""
    by_position = {entry.position: entry for entry in entries}
    unrun: set[int] = set()
    for step, (position, assistant, _) in enumerate(steps):
        for number in range(first_of[step], first_of[step] + len(assistant["tool_calls"])):
            text = own.get(number, {}).get("result")
            if text is None or text.startswith((INTERRUPTED, MAY_BE_ANOTHERS)):
                continue
            no = refused.get(number)
            if (no is not None and text == no.text and not no.unclear) or (
                by_position[position].harness and text.startswith(_SAID_BY_THE_HARNESS)
            ):
                unrun.add(number)
    return unrun


#: What a refused call reads when the person gave no reason.
DENIED = "User denied tool execution"

# BEGIN may-have-run
#: The texts, whole, that say a call was not run when all the harness knows is
#: that it did not run the call itself. A call that reads one of them reads that
#: it may have run, where a result the application recorded under the call's id,
#: or without an id for a call without one, could have been its own.
_WAS_NOT_RUN = (
    REPEATED_CALL_ID,
    REPLACED_BY_LATER_STEP,
    UNCLEAR_ANSWER,
    UNREADABLE_ANSWER,
    "No approval response provided",
)
# END may-have-run

#: The key a result entry carries, inside this module only, for its place
#: among the stored results.
_PLACE = "_harness_place"


def _given_id(position: int, index: int, taken: set[str]) -> str:
    """The id the request gives the call at ``index`` of the step at
    ``position``: nine letters and digits, which every provider accepts, made
    from the call's place alone, so every later request gives it the same."""
    again = 0
    while True:
        digest = hashlib.sha256(f"{position}:{index}:{again}".encode()).hexdigest()
        if digest[:9] not in taken:
            taken.add(digest[:9])
            return digest[:9]
        again += 1


def _ids_in(view: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        value
        for row in view
        for item in (*_dicts(row.get("tool_calls")), *_dicts(row.get("tool_results")))
        for key in ("id", "result_id", "tool_call_id", "tool_call_result_id")
        if isinstance(value := item.get(key), str)
    }


def _give_ids(view: list[dict[str, Any]], places: Sequence[int], positions: Sequence[int]) -> None:
    """Every call in the request has an id.

    A call stored with an empty id gets one made for the request. A call that
    has a result id is paired by that, and keeps its empty id. An empty result
    id is sent as the call's own id. The provider's own content of the step
    says the same. Nothing stored changes. ``places`` are the rows of the steps
    in ``view``, ``positions`` their positions in the thread.
    """
    taken = _ids_in(view)
    for at, position in zip(places, positions, strict=True):
        row = view[at]
        calls = row["tool_calls"]
        renamed: list[dict[str, Any]] = []
        for call in calls:
            if call["result_id"] is not None and is_empty(call["result_id"]):
                call["result_id"] = None if is_empty(call["id"]) else call["id"]
                renamed.append(call)
        nameless = [
            index
            for index, call in enumerate(calls)
            if is_empty(call["id"]) and call["result_id"] is None
        ]
        if not nameless and not renamed:
            continue
        requests = paired_requests(row)
        for index in nameless:
            calls[index]["id"] = _given_id(position, index, taken)
            for request, of in requests:
                if of == index:
                    request["tool_call_id"] = calls[index]["id"]
        named = [calls[index] for index in nameless]
        content = _named_content(row["additional_content"], "content_blocks", named)
        named = [call for call in calls if call in named or call in renamed]
        row["additional_content"] = _named_content(content, "output_items", named)


#: The items of each provider's own content that are tool calls, the key their
#: results name them by, and the key of their arguments.
_ITEMS = {
    "content_blocks": ("tool_use", "id", "input"),
    "output_items": ("function_call", "call_id", "arguments"),
}


def _named_content(
    content: Mapping[str, Any], kind: str, calls: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The provider's own content with these calls' items named by their ids.

    Content whose items are not these calls, in order, is left out, and the
    step is sent as its text and tool calls."""
    items = content.get(kind)
    if not calls or not isinstance(items, list):
        return dict(content)
    item_type, key, _ = _ITEMS[kind]
    items = [dict(item) if isinstance(item, dict) else item for item in items]
    lacking = [
        item
        for item in _dicts(items)
        if item.get("type") == item_type and is_empty(_text(item.get(key)))
    ]
    if [item.get("name") for item in lacking] != [call["name"] for call in calls]:
        return {name: value for name, value in content.items() if name != kind}
    for item, call in zip(lacking, calls, strict=True):
        item[key] = call["id"]
        if is_empty(_text(item.get("id"))):
            item.pop("id", None)
    return {**content, kind: items}


def _distinct_ids(
    view: list[dict[str, Any]], places: Sequence[int], positions: Sequence[int]
) -> None:
    """Every call id once in the request.

    An id that calls of several steps have (an application's copy of a step, or
    a provider that reuses ids) is kept by the first such call of the LATEST
    step. Every other call with it is sent under an id of its own, with its
    approval request and a result id equal to the call's. Nothing stored
    changes, and what may run is decided on the stored ids.
    """
    owners: dict[str, dict[int, list[int]]] = {}
    for step, at in enumerate(places):
        for index, call in enumerate(view[at]["tool_calls"]):
            if call["id"] != "":
                owners.setdefault(call["id"], {}).setdefault(step, []).append(index)
    taken = _ids_in(view)

    def fresh(base: str, at: int) -> str:
        while f"{base}-s{at}" in taken:
            at += 1000
        taken.add(f"{base}-s{at}")
        return f"{base}-s{at}"

    names: dict[int, dict[int, str]] = {}
    for call_id, steps in owners.items():
        latest = max(steps)
        for step, indexes in steps.items():
            for index in indexes:
                if index != indexes[0]:
                    new = _given_id(positions[step], index, taken)
                elif step != latest:
                    new = fresh(call_id, places[step])
                else:
                    continue
                names.setdefault(step, {})[index] = new
    result_ids = [call["result_id"] for at in places for call in view[at]["tool_calls"]]
    for step, new_ids in names.items():
        calls = view[places[step]]["tool_calls"]
        # A result id goes with the call's id when it is the same, or when
        # another call has it too.
        paired = {
            index
            for index in new_ids
            if (result_id := calls[index]["result_id"]) is not None
            and (result_id == calls[index]["id"] or result_ids.count(result_id) > 1)
        }
        _rename(view[places[step]], new_ids, paired)


def _distinct_result_ids(
    view: list[dict[str, Any]], places: Sequence[int], positions: Sequence[int]
) -> set[tuple[int, int]]:
    """Every id a result is paired by once in the request, after
    :func:`_distinct_ids`; the calls, by step and index, that got a new one.

    On Responses a call has an id of its own beside the ``call_id`` its result
    names, and a server may use that one again. The first such call of the
    LATEST step keeps it. Every other call with it keeps its own id, and is sent
    and answered under a result id made for the request. Nothing stored changes.
    """

    def paired_by(call: Mapping[str, Any]) -> str:
        return str(call["id"] if call["result_id"] is None else call["result_id"])

    keeps: dict[str, tuple[int, int]] = {}
    for step, at in enumerate(places):
        for index, call in enumerate(view[at]["tool_calls"]):
            if keeps.get(paired_by(call), (-1, 0))[0] < step:
                keeps[paired_by(call)] = (step, index)
    taken = _ids_in(view)
    changed: set[tuple[int, int]] = set()
    for step, at in enumerate(places):
        calls = view[at]["tool_calls"]
        new_ids = {
            index: _given_id(positions[step], index, taken)
            for index, call in enumerate(calls)
            if keeps[paired_by(call)] != (step, index)
        }
        if not new_ids:
            continue
        view[at]["additional_content"] = _renamed_content(
            view[at]["additional_content"],
            [{**call, "id": paired_by(call)} for call in calls],
            new_ids,
            new_ids,
            keep_item_id=True,
        )
        for index, new in new_ids.items():
            calls[index]["result_id"] = new
            changed.add((step, index))
    return changed


def _rename(row: dict[str, Any], new_ids: Mapping[int, str], paired: Container[int]) -> None:
    """The step's calls at these places under these ids, with what names them:
    the result id of the ``paired`` ones, the approval requests and the items of
    the provider's own content."""
    calls = row["tool_calls"]
    row["additional_content"] = _renamed_content(row["additional_content"], calls, new_ids, paired)
    kept = {call["id"] for index, call in enumerate(calls) if index not in new_ids}
    first_new: dict[str, str] = {}
    for index in sorted(new_ids):
        first_new.setdefault(calls[index]["id"], new_ids[index])
    for request, asked in paired_requests(row):
        if asked is not None:
            request["tool_call_id"] = new_ids.get(asked, request["tool_call_id"])
        elif request["tool_call_id"] not in kept:
            # A second question about a call goes with the call.
            request["tool_call_id"] = first_new.get(
                request["tool_call_id"], request["tool_call_id"]
            )
    for index, new in new_ids.items():
        calls[index]["id"] = new
        if index in paired:
            calls[index]["result_id"] = new


def _renamed_content(
    content: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    new_ids: Mapping[int, str],
    paired: Container[int],
    *,
    keep_item_id: bool = False,
) -> dict[str, Any]:
    """The provider's own content with the items of these calls under their new
    ids. ``calls`` still have the old ones.

    Only the id of a tool call item is replaced, in a copy. Everything else,
    such as reasoning with its signature or its encrypted text, goes back as it
    was stored. Where an old id is the ``id``, ``call_id`` or ``tool_use_id`` of any
    other item (no provider names a call deeper than that), or the items are not
    the step's calls with that id in order, that content is left out and the
    step is sent as its text and tool calls.
    """
    old = {calls[index]["id"] for index in new_ids}
    owners = [index for index, call in enumerate(calls) if call["id"] in old]
    sent = dict(content)
    for kind, (item_type, key, arguments) in _ITEMS.items():
        items = content.get(kind)
        if not isinstance(items, list):
            continue
        holding = [
            at
            for at, item in enumerate(items)
            if isinstance(item, dict)
            and any(_text(item.get(name)) in old for name in ("id", "call_id", "tool_use_id"))
        ]
        if not holding:
            continue
        if len(holding) != len(owners) or not all(
            items[at].get("type") == item_type
            and items[at].get("name") == calls[index]["name"]
            and _canonical(usable_arguments(items[at].get(arguments)))
            == _canonical(calls[index]["arguments"])
            for at, index in zip(holding, owners, strict=False)
        ):
            del sent[kind]
            continue
        renamed = list(items)
        for at, index in zip(holding, owners, strict=True):
            if index not in new_ids:
                continue
            item = dict(items[at])
            if item.get(key) == calls[index]["id"] or index in paired:
                item[key] = new_ids[index]
            if kind == "output_items" and not keep_item_id:
                # The item's own id is optional, and the old one names another.
                item.pop("id", None)
            renamed[at] = item
        sent[kind] = renamed
    return sent


def replaced_steps(
    messages: Sequence[StoredRow],
    needs_approval: Callable[[str], bool],
) -> list[tuple[int, list[tuple[dict[str, Any], str]]]]:
    """The gated calls with no result of their own of every SUPERSEDED
    tool-calling step, by the thread position of the step's assistant row.

    A step is superseded as :func:`superseded_at` says. Only a step
    that is not is resolved, so a decision for a superseded one never runs
    anything, whenever it was made. Each such call gets one result, so no
    gated call is left without an outcome. A call with a result in its own
    step's segment gets none; a result in another step's segment never counts
    for it.

    Each call comes with the text of that result. Only a call a person was
    asked about, in a step the harness recorded, is known never to have
    started, and reads that a later step replaced it. The application may have
    run a call of a step it recorded itself: that one reads what the no of the
    person who refused it says, or that it may have run. An unchanged copy of a call that
    never started (:func:`copies_of_waiting_calls`) reads what that call reads.
    """
    steps, superseded = _thread_steps(messages)
    paired = _paired(steps)
    # A started call may have run: it is answered "interrupted" in the replay
    # until its own result lands, never denied as replaced.
    started = started_calls(messages)
    closed = calls_that_may_have_run(messages)
    replaced: list[tuple[int, list[tuple[dict[str, Any], str]]]] = []
    by_application = {entry.position for entry in messages if not entry.harness}
    copies = copies_of_waiting_calls(messages) if by_application else {}
    standing = _standing_decisions(messages)
    # Read once for all steps: a chat has as many as it is long.
    asked_by: dict[int, set[str]] = {}
    for approval_id, asker in _asking_steps(messages).items():
        asked_by.setdefault(asker.position, set()).add(approval_id)
    for step, (position, assistant, _) in enumerate(steps):
        if not superseded[step]:
            continue
        requested = asked_calls(assistant, paired[step])
        # Of a copy of an earlier step nobody was asked anything.
        own = asked_by.get(position, set())
        # Nor is it clear for a call that more than one question could be about.
        unclear = (
            _unclear_answers(assistant, own, standing, INTERRUPTED, INTERRUPTED)
            if position in by_application
            else {}
        )
        never_ran = {index for index, approval_id in requested.items() if approval_id in own}
        uses = Counter(call["id"] for call in assistant["tool_calls"])
        reasons = {
            index: standing[approval_id]["reason"] or DENIED
            for index, approval_id in requested.items()
            if index in never_ran
            and approval_id in standing
            and not standing[approval_id]["approved"]
            and uses[assistant["tool_calls"][index]["id"]] == 1
        }
        if position in by_application:
            never_ran = {
                index
                for index, call in enumerate(assistant["tool_calls"])
                if copies.get((position, call_told(call))) and requested.get(index) not in own
            }
        calls = [
            (
                call,
                closed.get(
                    (position, index),
                    unclear.get(call["id"])
                    or (
                        REPLACED_BY_LATER_STEP
                        if index in never_ran
                        else (position in by_application and reasons.get(index)) or INTERRUPTED
                    ),
                ),
            )
            for index, call in enumerate(assistant["tool_calls"])
            if index not in paired[step]
            and (position, call["id"], call["name"]) not in started
            and (index in requested or (position, index) in closed or needs_approval(call["name"]))
        ]
        if calls:
            replaced.append((position, calls))
    return replaced


def replaced_approvals(messages: Sequence[StoredRow]) -> set[str]:
    """The approvals of every SUPERSEDED step whose call has not started and has no
    result of its own, or only the text that a later step replaced it: no answer to one
    of them runs anything any more, also before :func:`replaced_steps` has stored what
    the call reads."""
    steps, superseded = _thread_steps(messages)
    paired = _paired(steps)
    started = started_calls(messages)
    return {
        approval_id
        for step, (position, assistant, _) in enumerate(steps)
        if superseded[step]
        for index, approval_id in asked_calls(assistant, paired[step]).items()
        if paired[step].get(index, {}).get("result", REPLACED_BY_LATER_STEP)
        == REPLACED_BY_LATER_STEP
        and (
            position,
            assistant["tool_calls"][index]["id"],
            assistant["tool_calls"][index]["name"],
        )
        not in started
    }


def _may_not_be_the_replys_own(
    calls: Sequence[Mapping[str, Any]], content: Mapping[str, Any]
) -> set[str]:
    """The ids of the stored calls that may ask for no tool of the application: a
    call before the place where the provider switched models, and a tool the
    provider runs itself.

    In a stored Anthropic step an empty call stands for a block of another kind,
    such as the switch. A call before the last empty one may be of either model; a
    call after it is the serving model's. Another provider's empty call says
    nothing about the calls before it.
    """
    empty = [
        place
        for place, call in enumerate(calls)
        if not call.get("id") and not call.get("name") and not call.get("arguments")
    ]
    ids = [_text(call.get("id")) for call in calls]
    before = {own for own in ids[: empty[-1] if empty else 0] if own.startswith("toolu_")}
    blocks = _dicts(content.get("content_blocks"))
    switches = [place for place, block in enumerate(blocks) if block.get("type") == "fallback"]
    if switches:
        served = {_text(block.get("id")) for block in blocks[switches[-1] :]}
        before |= set(ids) - served
    # No recorded reply shows an id with mcptoolu_ reaching the application. It is
    # stopped as well, since a call to a tool of the application has none.
    ran = {own for own in ids if own.startswith(("srvtoolu_", "mcptoolu_"))}
    kinds = ("server_tool_use", "mcp_tool_use")
    return before | ran | {_text(b.get("id")) for b in blocks if b.get("type") in kinds}


def ambiguous_calls(assistant: Mapping[str, Any], content: object = None) -> set[str]:
    """The ids of the calls in one assistant turn whose approval expires rather than runs.

    A request for the call has no marker, and the call is stored as no
    arguments, so nothing says whether the model gave any; or the call may be one of
    :func:`_may_not_be_the_replys_own`. ``content`` is the turn's stored
    provider content, where the view leaves it out.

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
    calls = _dicts(assistant.get("tool_calls"))
    without_arguments = {
        _text(call.get("id"))
        for call in calls
        if isinstance(call.get("arguments"), Mapping) and len(call["arguments"]) == 0
    }
    held = content if isinstance(content, Mapping) else {}
    return (unmarked & without_arguments) | _may_not_be_the_replys_own(calls, held)


def _normalise(row: Mapping[str, Any], view: list[dict[str, Any]]) -> dict[str, Any] | None:
    kind = row.get("type")

    if kind == "assistant":
        return assistant_row(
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
                for call in _dicts(row.get("tool_calls"))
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

    # No client can send an entry that is no object, and a copy is sent once.
    return None if kind in (UNREADABLE_ENTRY, COPIED_ROW) else dict(row)


def _fold(earlier: Mapping[str, Any], later: Mapping[str, Any]) -> dict[str, Any]:
    """Two consecutive tool result rows as one.

    A later row's result for the SAME call replaces an earlier one, in the
    earlier one's position. The same call is the same call id, tool name and
    arguments, the n-th such result of a row replacing the n-th of the earlier
    one, never the call id alone: a provider may give two calls of one step the
    same id, and keyed by id one call's result would replace the other's.
    """
    results: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    decisions: dict[str, dict[str, Any]] = {}

    for row in (earlier, later):
        seen: dict[tuple[str, str, str], int] = {}
        for entry in row["tool_results"]:
            same = (entry["tool_call_id"], entry["tool_name"], _canonical(entry["args"]))
            seen[same] = seen.get(same, 0) + 1
            results[(same[0], same[1], same[2], seen[same])] = entry

    for decision in [*earlier["tool_approval_responses"], *later["tool_approval_responses"]]:
        decisions[decision["approval_id"]] = standing_decision(
            decisions.get(decision["approval_id"]), decision
        )

    return tool_result_row(list(results.values()), list(decisions.values()))


def _canonical(value: Any) -> str:
    """The arguments as one canonical string: sorted keys, no whitespace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


#: The largest whole number that a float holds without doubt: above it, two
#: different whole numbers can be one float.
_LARGEST_CERTAIN = 9007199254740991


def _same_numbers(one: Any, other: Any) -> bool:
    """Whether two sets of arguments are the same but for whole numbers written
    as ``1`` in one and ``1.0`` in the other. ``True`` is no number, and a
    number too large for a float to hold for certain is the same as none."""
    pairs = [(one, other)]
    while pairs:
        a, b = pairs.pop()
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                return False
            pairs.extend((value, b[key]) for key, value in a.items())
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return False
            pairs.extend(zip(a, b, strict=True))
        elif a != b or (
            type(a) is not type(b)
            and (isinstance(a, bool) or isinstance(b, bool) or abs(a) > _LARGEST_CERTAIN)
        ):
            return False
    return True


def told_again(calls: Sequence[ToolCallInput]) -> set[int]:
    """The places of the calls of one reply that are an earlier one of it told
    once more: the same id, result id, tool and arguments. Calls without an id
    are calls of their own."""
    seen: set[tuple[str, str | None, str, str]] = set()
    again: set[int] = set()
    for index, call in enumerate(calls):
        if call.id == "":
            continue
        told = (call.id, call.result_id, call.name, _canonical(call.arguments))
        if told in seen:
            again.add(index)
        seen.add(told)
    return again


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
